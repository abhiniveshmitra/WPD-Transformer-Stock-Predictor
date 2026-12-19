"""Modern PyTorch training engine with AdamW, cosine warmup, EMA, AMP, and multi-seed ensembling."""

from __future__ import annotations

import copy
import logging
import math
import random
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from scipy.stats import spearmanr
from torch.utils.data import DataLoader, Sampler

from wpd_transformer.config import TrainingConfig
from wpd_transformer.dataset import WaveletSequenceDataset
from wpd_transformer.losses import FinancialMultiTaskLoss

logger = logging.getLogger(__name__)


class CrossSectionalDateBatchSampler(Sampler[List[int]]):
    """Yields one batch per trading date containing all stocks observed on that date."""

    def __init__(self, dataset: WaveletSequenceDataset, shuffle_dates: bool = True, seed: int = 42) -> None:
        super().__init__()
        by_date: Dict[Any, List[int]] = {}
        dates, _, _ = dataset.get_metadata()
        for idx, dt in enumerate(dates):
            by_date.setdefault(dt, []).append(idx)
        self.batches = list(by_date.values())
        self.shuffle_dates = shuffle_dates
        self.rng = random.Random(seed)

    def __iter__(self):
        order = list(range(len(self.batches)))
        if self.shuffle_dates:
            self.rng.shuffle(order)
        for i in order:
            yield self.batches[i]

    def __len__(self) -> int:
        return len(self.batches)


def set_seed(seed: int) -> None:
    """Set deterministic RNG seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(prefer: str = "auto") -> torch.device:
    if prefer == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(prefer)


def build_optimizer(model: nn.Module, lr: float, weight_decay: float) -> torch.optim.AdamW:
    """AdamW excluding biases, LayerNorm/RMSNorm, RevIN affine, and embeddings from decay."""
    decay_params, no_decay_params = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if (
            param.ndim < 2
            or "bias" in name
            or "norm" in name
            or "revin" in name
            or "emb" in name
            or "gamma" in name
        ):
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    param_groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(param_groups, lr=lr, betas=(0.9, 0.98))


def build_cosine_warmup_scheduler(
    optimizer: torch.optim.Optimizer,
    total_steps: int,
    warmup_ratio: float = 0.1,
    min_lr_ratio: float = 0.02,
) -> torch.optim.lr_scheduler.LambdaLR:
    warmup_steps = max(1, int(total_steps * warmup_ratio))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        progress = min(max(progress, 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


class ModelEMA:
    """Exponential Moving Average (EMA) of model parameters for smoother generalization."""

    def __init__(self, model: nn.Module, decay: float = 0.995) -> None:
        self.decay = float(decay)
        self.shadow: Dict[str, torch.Tensor] = {
            k: v.detach().clone().float() for k, v in model.state_dict().items()
        }

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        for k, v in model.state_dict().items():
            if not v.is_floating_point():
                self.shadow[k].copy_(v.detach())
            else:
                self.shadow[k].mul_(self.decay).add_(v.detach().float(), alpha=1.0 - self.decay)

    def copy_to(self, model: nn.Module) -> None:
        state = {k: v.to(dtype=model.state_dict()[k].dtype) for k, v in self.shadow.items()}
        model.load_state_dict(state, strict=True)


@dataclass
class PredictionBundle:
    """Predictions returned by a neural model (or multi-seed ensemble)."""

    mean: np.ndarray        # (N, H)
    quantiles: np.ndarray   # (N, H, 3)
    dir_prob: np.ndarray    # (N, H)


@dataclass
class TrainResult:
    model: nn.Module
    best_epoch: int
    best_val_score: float
    best_val_loss: float
    best_val_ic: float
    history: List[Dict[str, float]]


@torch.no_grad()
def predict_dataset(
    model: nn.Module,
    dataset: WaveletSequenceDataset,
    batch_size: int,
    device: torch.device,
    num_workers: int = 0,
    cross_sectional: bool = False,
) -> Tuple[PredictionBundle, np.ndarray]:
    """Run deterministic inference on a WaveletSequenceDataset."""
    if cross_sectional:
        sampler = CrossSectionalDateBatchSampler(dataset, shuffle_dates=False)
        loader = DataLoader(dataset, batch_sampler=sampler, num_workers=num_workers)
    else:
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    model.eval()
    means, quants, probs, targets = [], [], [], []
    order_indices: List[int] = []
    if cross_sectional:
        for b_idx in sampler.batches:
            order_indices.extend(b_idx)
    for xb, xc, y, tid, sid in loader:
        xb = xb.to(device)
        xc = xc.to(device)
        tid = tid.to(device)
        sid = sid.to(device)
        try:
            out = model(xb, xc, ticker_id=tid, sector_id=sid, cross_sectional=cross_sectional)
        except TypeError:
            out = model(xb, xc, ticker_id=tid, sector_id=sid)
        means.append(out["mean"].cpu().numpy())
        quants.append(out["quantiles"].cpu().numpy())
        probs.append(torch.sigmoid(out["dir_logit"]).cpu().numpy())
        targets.append(y.numpy())

    mean_arr = np.concatenate(means, axis=0).astype(np.float64)
    q_arr = np.concatenate(quants, axis=0).astype(np.float64)
    p_arr = np.concatenate(probs, axis=0).astype(np.float64)
    y_true = np.concatenate(targets, axis=0).astype(np.float64)

    if cross_sectional and order_indices:
        # Un-permute back to exact dataset sample index order
        inv = np.argsort(np.asarray(order_indices, dtype=np.int64))
        mean_arr, q_arr, p_arr, y_true = mean_arr[inv], q_arr[inv], p_arr[inv], y_true[inv]

    bundle = PredictionBundle(mean=mean_arr, quantiles=q_arr, dir_prob=p_arr)
    return bundle, y_true


def _safe_spearman(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 5 or np.std(a) < 1e-9 or np.std(b) < 1e-9:
        return 0.0
    stat = float(spearmanr(a, b).statistic)
    return stat if np.isfinite(stat) else 0.0


def train_single_model(
    model: nn.Module,
    train_ds: WaveletSequenceDataset,
    val_ds: WaveletSequenceDataset,
    cfg: TrainingConfig,
    n_horizons: int,
    primary_horizon_idx: int,
    quantiles: Tuple[float, ...] = (0.1, 0.5, 0.9),
    device: Optional[torch.device] = None,
    seed: int = 42,
    cross_sectional: bool = False,
) -> TrainResult:
    """Train one PyTorch model with AdamW, cosine warmup, EMA, AMP, and early stopping."""
    set_seed(seed)
    device = device or get_device()
    model = model.to(device)

    if cross_sectional:
        train_loader = DataLoader(
            train_ds,
            batch_sampler=CrossSectionalDateBatchSampler(train_ds, shuffle_dates=True, seed=seed),
            num_workers=cfg.num_workers,
        )
    else:
        train_loader = DataLoader(
            train_ds,
            batch_size=min(cfg.batch_size, max(8, len(train_ds))),
            shuffle=True,
            drop_last=False,
            num_workers=cfg.num_workers,
        )
    val_batch = max(cfg.batch_size, 256)

    criterion = FinancialMultiTaskLoss(
        cfg=cfg,
        n_horizons=n_horizons,
        primary_horizon_idx=primary_horizon_idx,
        quantiles=quantiles,
    ).to(device)
    optimizer = build_optimizer(model, lr=cfg.lr, weight_decay=cfg.weight_decay)
    total_steps = max(1, len(train_loader) * cfg.epochs)
    scheduler = build_cosine_warmup_scheduler(optimizer, total_steps=total_steps, warmup_ratio=cfg.warmup_ratio)

    use_amp = bool(cfg.use_amp and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    ema = ModelEMA(model, decay=cfg.ema_decay) if cfg.ema_decay > 0 else None
    # Pre-allocate single evaluation model & DataLoader once outside the epoch loop
    eval_model = copy.deepcopy(model) if ema is not None else model
    if cross_sectional:
        val_loader = DataLoader(
            val_ds,
            batch_sampler=CrossSectionalDateBatchSampler(val_ds, shuffle_dates=False, seed=seed),
            num_workers=cfg.num_workers,
        )
    else:
        val_loader = DataLoader(val_ds, batch_size=val_batch, shuffle=False, num_workers=cfg.num_workers)

    best_score = float("inf")
    best_val_loss = float("inf")
    best_val_ic = 0.0
    best_epoch = 0
    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    no_improve = 0
    history: List[Dict[str, float]] = []

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        tr_loss_sum = 0.0
        n_batches = 0
        for xb, xc, y, tid, sid in train_loader:
            xb = xb.to(device)
            xc = xc.to(device)
            y = y.to(device)
            tid = tid.to(device)
            sid = sid.to(device)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                try:
                    out = model(xb, xc, ticker_id=tid, sector_id=sid, cross_sectional=cross_sectional)
                except TypeError:
                    out = model(xb, xc, ticker_id=tid, sector_id=sid)
                loss, _ = criterion(out, y)
                if hasattr(model, "wavelet_reg_loss"):
                    w_reg = model.wavelet_reg_loss()
                    if w_reg is not None:
                        loss = loss + w_reg

            if not torch.isfinite(loss):
                continue

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            if ema is not None:
                ema.update(model)

            tr_loss_sum += float(loss.detach().item())
            n_batches += 1

        train_loss = tr_loss_sum / max(1, n_batches)

        # Evaluate using pre-allocated EMA model (avoids per-epoch deepcopy overhead)
        if ema is not None:
            ema.copy_to(eval_model)
        eval_model.eval()

        val_loss_sum = 0.0
        val_batches = 0
        val_preds, val_tgts = [], []
        with torch.no_grad():
            for xb, xc, y, tid, sid in val_loader:
                xb, xc, y = xb.to(device), xc.to(device), y.to(device)
                tid, sid = tid.to(device), sid.to(device)
                try:
                    out = eval_model(xb, xc, ticker_id=tid, sector_id=sid, cross_sectional=cross_sectional)
                except TypeError:
                    out = eval_model(xb, xc, ticker_id=tid, sector_id=sid)
                vloss, _ = criterion(out, y)
                val_loss_sum += float(vloss.item())
                val_batches += 1
                val_preds.append(out["mean"][:, primary_horizon_idx].cpu().numpy())
                val_tgts.append(y[:, primary_horizon_idx].cpu().numpy())

        val_loss = val_loss_sum / max(1, val_batches)
        vp = np.concatenate(val_preds)
        vt = np.concatenate(val_tgts)
        val_ic = _safe_spearman(vp, vt)

        # Composite model-selection criterion: lower is better (rewards both low loss and high rank IC)
        val_score = val_loss - 0.15 * val_ic

        history.append(
            {
                "epoch": float(epoch),
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_ic": val_ic,
                "val_score": val_score,
                "lr": float(optimizer.param_groups[0]["lr"]),
            }
        )

        if val_score < best_score - 1e-6:
            best_score = val_score
            best_val_loss = val_loss
            best_val_ic = val_ic
            best_epoch = epoch
            best_state = {k: v.detach().clone() for k, v in eval_model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= cfg.patience:
                break

    model.load_state_dict(best_state, strict=True)
    return TrainResult(
        model=model,
        best_epoch=best_epoch,
        best_val_score=best_score,
        best_val_loss=best_val_loss,
        best_val_ic=best_val_ic,
        history=history,
    )


def train_and_predict_ensemble(
    model_factory: Callable[[], nn.Module],
    train_ds: WaveletSequenceDataset,
    val_ds: WaveletSequenceDataset,
    test_ds: WaveletSequenceDataset,
    cfg: TrainingConfig,
    n_horizons: int,
    primary_horizon_idx: int,
    quantiles: Tuple[float, ...] = (0.1, 0.5, 0.9),
    device: Optional[torch.device] = None,
    label: str = "WPD-PatchTransformer",
    cross_sectional: bool = False,
) -> Tuple[PredictionBundle, PredictionBundle, List[TrainResult]]:
    """Train a multi-seed ensemble and average mean, quantile, and directional probability outputs."""
    device = device or get_device()
    seeds = list(cfg.seeds) if cfg.seeds else [42]

    val_bundles: List[PredictionBundle] = []
    test_bundles: List[PredictionBundle] = []
    results: List[TrainResult] = []

    for seed in seeds:
        model = model_factory()
        res = train_single_model(
            model=model,
            train_ds=train_ds,
            val_ds=val_ds,
            cfg=cfg,
            n_horizons=n_horizons,
            primary_horizon_idx=primary_horizon_idx,
            quantiles=quantiles,
            device=device,
            seed=seed,
            cross_sectional=cross_sectional,
        )
        results.append(res)
        vb, _ = predict_dataset(
            res.model, val_ds, batch_size=max(cfg.batch_size, 256), device=device, cross_sectional=cross_sectional
        )
        tb, _ = predict_dataset(
            res.model, test_ds, batch_size=max(cfg.batch_size, 256), device=device, cross_sectional=cross_sectional
        )
        val_bundles.append(vb)
        test_bundles.append(tb)
        logger.info(
            "  [%s | seed=%d] best_epoch=%d val_loss=%.4f val_ic=%.4f",
            label, seed, res.best_epoch, res.best_val_loss, res.best_val_ic,
        )

    def _avg(bundles: List[PredictionBundle]) -> PredictionBundle:
        return PredictionBundle(
            mean=np.mean([b.mean for b in bundles], axis=0),
            quantiles=np.mean([b.quantiles for b in bundles], axis=0),
            dir_prob=np.mean([b.dir_prob for b in bundles], axis=0),
        )

    return _avg(val_bundles), _avg(test_bundles), results
