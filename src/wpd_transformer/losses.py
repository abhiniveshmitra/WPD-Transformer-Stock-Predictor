"""Financial-aware multi-task loss functions.

Combines:
  1. Huber loss (robust to fat-tailed equity return shocks).
  2. Differentiable Pearson IC (correlation) loss — directly optimizes ranking signal
     and prevents the classic MSE collapse-to-zero failure mode on noisy returns.
  3. Multi-quantile pinball loss for calibrated uncertainty bands [q10, q50, q90].
  4. Directional BCE auxiliary loss with logits for sign accuracy.
  5. Horizon weighting (primary horizon weighted higher than auxiliary horizons).
"""

from __future__ import annotations

from typing import Dict, List, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from wpd_transformer.config import TrainingConfig


def pearson_ic_loss(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """1 - mean Pearson correlation across batch (returns 0 if batch variance vanishes)."""
    if pred.shape[0] < 4:
        return pred.new_zeros(())
    p = pred - pred.mean(dim=0, keepdim=True)
    t = target - target.mean(dim=0, keepdim=True)
    p_var = (p * p).mean(dim=0)
    t_var = (t * t).mean(dim=0)
    valid = (t_var > 1e-8) & (p_var > 1e-10)
    if not torch.any(valid):
        return pred.new_zeros(())
    p_std = torch.sqrt(p_var + eps)
    t_std = torch.sqrt(t_var + eps)
    corr = (p * t).mean(dim=0) / (p_std * t_std)
    corr = corr[valid].clamp(-1.0, 1.0)
    return 1.0 - corr.mean()


def pinball_loss(
    quantiles_pred: torch.Tensor,
    target: torch.Tensor,
    quantiles: Sequence[float] = (0.1, 0.5, 0.9),
) -> torch.Tensor:
    """Pinball (quantile) loss for predictions of shape (B, H, Q) vs target (B, H)."""
    q_t = torch.tensor(list(quantiles), device=target.device, dtype=target.dtype).view(1, 1, -1)
    diff = target.unsqueeze(-1) - quantiles_pred
    loss = torch.maximum(q_t * diff, (q_t - 1.0) * diff)
    return loss


class FinancialMultiTaskLoss(nn.Module):
    """Weighted multi-horizon Huber + IC + Pinball + Directional BCE loss."""

    def __init__(
        self,
        cfg: TrainingConfig,
        n_horizons: int,
        primary_horizon_idx: int = 0,
        quantiles: Sequence[float] = (0.1, 0.5, 0.9),
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.quantiles = list(quantiles)
        weights = torch.full((n_horizons,), cfg.aux_horizon_weight, dtype=torch.float32)
        weights[primary_horizon_idx] = cfg.primary_horizon_weight
        weights = weights / weights.sum()
        self.register_buffer("horizon_weights", weights)

    def forward(
        self,
        outputs: Dict[str, torch.Tensor],
        target: torch.Tensor,
    ) -> tuple[torch.Tensor, Dict[str, float]]:
        w = self.horizon_weights.to(target.device, dtype=target.dtype)
        mean_pred = outputs["mean"]
        q_pred = outputs["quantiles"]
        dir_logit = outputs["dir_logit"]

        # 1. Huber regression loss per horizon
        hub_per_h = F.huber_loss(mean_pred, target, reduction="none", delta=self.cfg.huber_delta).mean(dim=0)
        loss_huber = torch.sum(hub_per_h * w)

        # 2. Correlation (IC) loss across batch per horizon
        loss_ic = pearson_ic_loss(mean_pred, target) if self.cfg.ic_loss_weight > 0 else target.new_zeros(())

        # 3. Quantile pinball loss
        pb_per_h = pinball_loss(q_pred, target, self.quantiles).mean(dim=(0, 2))
        loss_q = torch.sum(pb_per_h * w)

        # 4. Directional BCE auxiliary loss (ignore exact zeros with soft 0.5 label? Better: (target > 0))
        y_dir = (target > 0.0).to(target.dtype)
        bce_per_h = F.binary_cross_entropy_with_logits(dir_logit, y_dir, reduction="none").mean(dim=0)
        loss_dir = torch.sum(bce_per_h * w)

        total = (
            loss_huber
            + self.cfg.ic_loss_weight * loss_ic
            + self.cfg.quantile_loss_weight * loss_q
            + self.cfg.dir_loss_weight * loss_dir
        )
        parts = {
            "total": float(total.detach().item()),
            "huber": float(loss_huber.detach().item()),
            "ic": float(loss_ic.detach().item()),
            "pinball": float(loss_q.detach().item()),
            "dir": float(loss_dir.detach().item()),
        }
        return total, parts
