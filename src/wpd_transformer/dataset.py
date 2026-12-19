"""Purged walk-forward cross-validation, leak-free scaling, and PyTorch panel datasets.

Key guarantees:
  1. Scalers are fit strictly on training fold indices ONLY (per-feature, NOT per-timestep).
  2. Purging removes training/validation samples whose forward target window [t, t+H]
     overlaps with the start of validation or test splits.
  3. Embargo removes ``embargo_days`` immediately after a validation/test boundary to
     dampen serial-correlation leakage (López de Prado, 2018).
  4. Sequence windows strictly respect chronological order: a sequence predicting
     target at date t uses feature rows [t - seq_length + 1, ..., t].
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from wpd_transformer.config import CVConfig
from wpd_transformer.features import AssetFeatureBundle


@dataclass(frozen=True)
class WalkForwardSplit:
    """Date boundaries for one purged expanding/rolling walk-forward fold."""

    fold: int
    train_dates: pd.DatetimeIndex
    val_dates: pd.DatetimeIndex
    test_dates: pd.DatetimeIndex
    purge_days: int
    embargo_days: int


def make_walk_forward_splits(
    all_dates: pd.DatetimeIndex,
    cv_cfg: CVConfig,
    max_horizon: int,
) -> List[WalkForwardSplit]:
    """Generate chronological purged walk-forward (train, val, test) date splits."""
    dates = pd.DatetimeIndex(sorted(all_dates.unique()))
    n = len(dates)
    purge = max(int(max_horizon), 1)
    embargo = max(int(cv_cfg.embargo_days), 0)

    test_days = int(cv_cfg.test_days)
    n_splits = int(cv_cfg.n_splits)
    min_train = int(cv_cfg.min_train_days)

    # Adapt test_days gracefully if dataset is shorter than ideal default (e.g. smoke tests)
    needed_min = min_train + purge + embargo + test_days
    if n < needed_min:
        test_days = max(40, int(n * 0.15))
        min_train = max(120, n - n_splits * test_days - purge - embargo)
        if min_train < 80:
            n_splits = 1
            test_days = max(30, int(n * 0.2))
            min_train = n - test_days - purge - embargo
            if min_train < 40:
                raise ValueError(
                    f"Insufficient trading days ({n}) for walk-forward CV with max_horizon={max_horizon}."
                )

    splits: List[WalkForwardSplit] = []
    # Anchor folds backwards from the most recent trading date so every fold covers full test_days
    total_test_span = n_splits * test_days
    first_test_start = n - total_test_span
    while first_test_start - purge < min_train and n_splits > 1:
        n_splits -= 1
        total_test_span = n_splits * test_days
        first_test_start = n - total_test_span

    for f_idx in range(n_splits):
        test_start = first_test_start + f_idx * test_days
        test_end = test_start + test_days if f_idx < n_splits - 1 else n

        # Purge: drop samples whose target horizon overlaps test_start
        pre_test_end = test_start - purge - embargo
        if cv_cfg.expanding:
            pre_test_start = 0
        else:
            pre_test_start = max(0, pre_test_end - min_train)

        if pre_test_end - pre_test_start < 60:
            continue

        total_pre = pre_test_end - pre_test_start
        val_len = max(30, int(total_pre * cv_cfg.val_ratio))
        val_start = pre_test_end - val_len
        # Purge between train and val so train targets do not overlap val dates
        train_end = val_start - purge
        if train_end - pre_test_start < 40:
            continue

        splits.append(
            WalkForwardSplit(
                fold=f_idx,
                train_dates=dates[pre_test_start:train_end],
                val_dates=dates[val_start:pre_test_end],
                test_dates=dates[test_start:test_end],
                purge_days=purge,
                embargo_days=embargo,
            )
        )

    if not splits:
        raise ValueError(
            f"Could not construct any valid walk-forward splits from {n} dates "
            f"(min_train={min_train}, test_days={test_days}, purge={purge})."
        )
    return splits


class FeatureScaler:
    """Per-feature robust scaler (median/IQR) fit strictly on training samples."""

    def __init__(self, clip: float = 6.0, method: str = "robust") -> None:
        self.clip = clip
        self.method = method
        self.center_: Optional[np.ndarray] = None
        self.scale_: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray) -> "FeatureScaler":
        arr = np.asarray(X, dtype=np.float64)
        flat = arr.reshape(-1, arr.shape[-1])
        if self.method == "robust":
            med = np.nanmedian(flat, axis=0)
            q75 = np.nanpercentile(flat, 75, axis=0)
            q25 = np.nanpercentile(flat, 25, axis=0)
            iqr = q75 - q25
            std = np.nanstd(flat, axis=0)
            # Fall back to std when IQR is near zero (e.g., sparse or binary indicators)
            scale = np.where(iqr > 1e-6, iqr / 1.349, np.where(std > 1e-6, std, 1.0))
            self.center_ = np.nan_to_num(med, nan=0.0)
            self.scale_ = np.nan_to_num(scale, nan=1.0)
        elif self.method == "standard":
            mu = np.nanmean(flat, axis=0)
            std = np.nanstd(flat, axis=0)
            self.center_ = np.nan_to_num(mu, nan=0.0)
            self.scale_ = np.where(np.isfinite(std) & (std > 1e-6), std, 1.0)
        else:
            raise ValueError(f"Unknown scaler method: {self.method}")
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.center_ is None or self.scale_ is None:
            raise RuntimeError("FeatureScaler must be fit before transform().")
        arr = np.asarray(X, dtype=np.float32)
        c = self.center_.astype(np.float32)
        s = self.scale_.astype(np.float32)
        scaled = (arr - c) / s
        return np.clip(np.nan_to_num(scaled, nan=0.0, posinf=self.clip, neginf=-self.clip), -self.clip, self.clip)

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)


class WaveletSequenceDataset(Dataset):
    """Memory-efficient multi-asset sequence dataset without copying overlapping windows.

    Stores per-asset feature arrays once and indexes ``(asset_idx, end_pos)`` pairs
    so ``X_bands[end_pos - seq_len + 1 : end_pos + 1]`` is sliced lazily at batch time.
    """

    def __init__(
        self,
        bands_list: Sequence[np.ndarray],
        ctx_list: Sequence[np.ndarray],
        y_list: Sequence[np.ndarray],
        dates_list: Sequence[pd.DatetimeIndex],
        tickers: Sequence[str],
        ticker_ids: Sequence[int],
        sector_ids: Sequence[int],
        sample_index: List[Tuple[int, int]],
        seq_length: int,
        target_clip: Optional[float] = 5.0,
    ) -> None:
        self.bands = [torch.from_numpy(np.ascontiguousarray(b, dtype=np.float32)) for b in bands_list]
        self.ctx = [torch.from_numpy(np.ascontiguousarray(c, dtype=np.float32)) for c in ctx_list]
        self.y = [torch.from_numpy(np.ascontiguousarray(y, dtype=np.float32)) for y in y_list]
        self.dates_list = list(dates_list)
        self.tickers = list(tickers)
        self.ticker_ids = list(ticker_ids)
        self.sector_ids = list(sector_ids)
        self.sample_index = sample_index
        self.seq_length = int(seq_length)
        self.target_clip = target_clip

    def __len__(self) -> int:
        return len(self.sample_index)

    def __getitem__(self, idx: int):
        a_idx, end_pos = self.sample_index[idx]
        start_pos = end_pos - self.seq_length + 1
        xb = self.bands[a_idx][start_pos : end_pos + 1]   # (T, C_wave, K)
        xc = self.ctx[a_idx][start_pos : end_pos + 1]     # (T, C_ctx)
        y = self.y[a_idx][end_pos]                        # (H,)
        if self.target_clip is not None:
            y = torch.clamp(y, -self.target_clip, self.target_clip)
        t_id = torch.tensor(self.ticker_ids[a_idx], dtype=torch.long)
        s_id = torch.tensor(self.sector_ids[a_idx], dtype=torch.long)
        return xb, xc, y, t_id, s_id

    def get_metadata(self) -> Tuple[List[pd.Timestamp], List[str], np.ndarray]:
        """Return aligned (dates, tickers, raw_positions) for every indexed sample."""
        dates = [self.dates_list[a][p] for a, p in self.sample_index]
        tickers = [self.tickers[a] for a, _ in self.sample_index]
        positions = np.array([(a, p) for a, p in self.sample_index], dtype=np.int64)
        return dates, tickers, positions


@dataclass
class FoldData:
    """Prepared PyTorch datasets, scalers, and tabular arrays for one CV fold."""

    split: WalkForwardSplit
    train_ds: WaveletSequenceDataset
    val_ds: WaveletSequenceDataset
    test_ds: WaveletSequenceDataset
    bands_scaler: FeatureScaler
    ctx_scaler: FeatureScaler
    ticker_to_id: Dict[str, int]
    sector_to_id: Dict[str, int]
    # Tabular matrices for fair baseline comparison (aligned to exact same sample dates!)
    X_tab_train: np.ndarray
    y_tab_train: np.ndarray
    X_tab_val: np.ndarray
    y_tab_val: np.ndarray
    X_tab_test: np.ndarray
    y_tab_test: np.ndarray
    # Unclipped evaluation arrays aligned 1:1 with test_ds
    test_meta_df: pd.DataFrame
    val_meta_df: pd.DataFrame
    feature_names_tab: List[str]
    n_wave_channels: int
    n_bands: int
    n_ctx_channels: int


def build_fold_data(
    bundles: Dict[str, AssetFeatureBundle],
    split: WalkForwardSplit,
    seq_length: int,
    primary_horizon_idx: int = 0,
    target_clip_train: float = 5.0,
) -> FoldData:
    """Construct leak-free scaled sequence datasets + aligned tabular baseline matrices."""
    ticker_list = sorted(bundles.keys())
    sector_list = sorted({bundles[t].sector for t in ticker_list})
    ticker_to_id = {t: i for i, t in enumerate(ticker_list)}
    sector_to_id = {s: i for i, s in enumerate(sector_list)}

    train_set = set(split.train_dates)
    val_set = set(split.val_dates)
    test_set = set(split.test_dates)

    # 1. Fit feature scalers STRICTLY on training dates across all assets
    train_bands_chunks: List[np.ndarray] = []
    train_ctx_chunks: List[np.ndarray] = []
    for t in ticker_list:
        b = bundles[t]
        mask = b.dates.isin(train_set)
        if np.any(mask):
            # Reshape (N, C, K) -> (N, C*K) so each (feature, band) is scaled consistently across time
            n_m = int(np.sum(mask))
            train_bands_chunks.append(b.X_bands[mask].reshape(n_m, -1))
            train_ctx_chunks.append(b.X_context[mask])

    if not train_bands_chunks:
        raise ValueError(f"Fold {split.fold}: no training rows matched train_dates.")

    bands_scaler = FeatureScaler(clip=6.0, method="robust").fit(np.concatenate(train_bands_chunks, axis=0))
    ctx_scaler = FeatureScaler(clip=6.0, method="robust").fit(np.concatenate(train_ctx_chunks, axis=0))

    # 2. Scale each asset using ONLY train-fit scaler, and index sequence endpoints per split
    scaled_bands_list: List[np.ndarray] = []
    scaled_ctx_list: List[np.ndarray] = []
    y_list: List[np.ndarray] = []
    dates_list: List[pd.DatetimeIndex] = []
    t_ids: List[int] = []
    s_ids: List[int] = []

    train_idx: List[Tuple[int, int]] = []
    val_idx: List[Tuple[int, int]] = []
    test_idx: List[Tuple[int, int]] = []

    x_tab_tr, y_tab_tr = [], []
    x_tab_va, y_tab_va = [], []
    x_tab_te, y_tab_te = [], []
    val_meta_rows, test_meta_rows = [], []

    feature_names_tab = list(bundles[ticker_list[0]].raw_df.columns)
    n_wave_channels = bundles[ticker_list[0]].X_bands.shape[1]
    n_bands = bundles[ticker_list[0]].X_bands.shape[2]
    n_ctx_channels = bundles[ticker_list[0]].X_context.shape[1]

    for a_idx, t in enumerate(ticker_list):
        b = bundles[t]
        n = len(b.dates)
        xb_scaled = bands_scaler.transform(b.X_bands.reshape(n, -1)).reshape(n, n_wave_channels, n_bands)
        xc_scaled = ctx_scaler.transform(b.X_context)
        scaled_bands_list.append(xb_scaled)
        scaled_ctx_list.append(xc_scaled)
        y_list.append(b.y_model)
        dates_list.append(b.dates)
        t_ids.append(ticker_to_id[t])
        s_ids.append(sector_to_id[b.sector])

        raw_np = b.raw_df.to_numpy(dtype=np.float32)
        # Note: sequence endpoint pos >= seq_length - 1 can look strictly backward into prior dates
        # (causal history warmup is completely leak-free!).
        for pos in range(seq_length - 1, n):
            dt = b.dates[pos]
            if dt in train_set:
                train_idx.append((a_idx, pos))
                x_tab_tr.append(raw_np[pos])
                y_tab_tr.append(np.clip(b.y_model[pos, primary_horizon_idx], -target_clip_train, target_clip_train))
            elif dt in val_set:
                val_idx.append((a_idx, pos))
                x_tab_va.append(raw_np[pos])
                y_tab_va.append(b.y_model[pos, primary_horizon_idx])
                val_meta_rows.append(
                    {
                        "Date": dt,
                        "Ticker": t,
                        "Sector": b.sector,
                        "y_model": float(b.y_model[pos, primary_horizon_idx]),
                        "y_raw_ret": float(b.y_raw_ret[pos, primary_horizon_idx]),
                        "y_excess_ret": float(b.y_excess_ret[pos, primary_horizon_idx]),
                        "y_log_ret": float(b.y_log_ret[pos, primary_horizon_idx]),
                        "next_day_ret": float(b.next_day_ret[pos]),
                        "daily_vol": float(b.daily_vol[pos]),
                    }
                )
            elif dt in test_set:
                test_idx.append((a_idx, pos))
                x_tab_te.append(raw_np[pos])
                y_tab_te.append(b.y_model[pos, primary_horizon_idx])
                test_meta_rows.append(
                    {
                        "Date": dt,
                        "Ticker": t,
                        "Sector": b.sector,
                        "y_model": float(b.y_model[pos, primary_horizon_idx]),
                        "y_raw_ret": float(b.y_raw_ret[pos, primary_horizon_idx]),
                        "y_excess_ret": float(b.y_excess_ret[pos, primary_horizon_idx]),
                        "y_log_ret": float(b.y_log_ret[pos, primary_horizon_idx]),
                        "next_day_ret": float(b.next_day_ret[pos]),
                        "daily_vol": float(b.daily_vol[pos]),
                    }
                )

    if not train_idx or not val_idx or not test_idx:
        raise ValueError(
            f"Fold {split.fold} has empty split after sequence indexing: "
            f"train={len(train_idx)}, val={len(val_idx)}, test={len(test_idx)}"
        )

    train_ds = WaveletSequenceDataset(
        scaled_bands_list, scaled_ctx_list, y_list, dates_list, ticker_list, t_ids, s_ids,
        train_idx, seq_length=seq_length, target_clip=target_clip_train,
    )
    val_ds = WaveletSequenceDataset(
        scaled_bands_list, scaled_ctx_list, y_list, dates_list, ticker_list, t_ids, s_ids,
        val_idx, seq_length=seq_length, target_clip=None,
    )
    test_ds = WaveletSequenceDataset(
        scaled_bands_list, scaled_ctx_list, y_list, dates_list, ticker_list, t_ids, s_ids,
        test_idx, seq_length=seq_length, target_clip=None,
    )

    return FoldData(
        split=split,
        train_ds=train_ds,
        val_ds=val_ds,
        test_ds=test_ds,
        bands_scaler=bands_scaler,
        ctx_scaler=ctx_scaler,
        ticker_to_id=ticker_to_id,
        sector_to_id=sector_to_id,
        X_tab_train=np.asarray(x_tab_tr, dtype=np.float32),
        y_tab_train=np.asarray(y_tab_tr, dtype=np.float32),
        X_tab_val=np.asarray(x_tab_va, dtype=np.float32),
        y_tab_val=np.asarray(y_tab_va, dtype=np.float32),
        X_tab_test=np.asarray(x_tab_te, dtype=np.float32),
        y_tab_test=np.asarray(y_tab_te, dtype=np.float32),
        test_meta_df=pd.DataFrame(test_meta_rows),
        val_meta_df=pd.DataFrame(val_meta_rows),
        feature_names_tab=feature_names_tab,
        n_wave_channels=n_wave_channels,
        n_bands=n_bands,
        n_ctx_channels=n_ctx_channels,
    )
