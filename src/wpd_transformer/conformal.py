"""Strictly causal Adaptive Conformalized Quantile Regression (ACI + CQR).

Fixes empirical under-coverage of finite-sample quantile neural heads under fat-tailed
equity returns and volatility regime shifts.

References:
  - Romano, Patterson & Candès (NeurIPS 2019): Conformalized Quantile Regression (CQR)
  - Gibbs & Candès (NeurIPS 2021): Adaptive Conformal Inference Under Distribution Shift (ACI)

Causality guarantee:
  For an ``h``-day ahead forecast issued at close ``t``, its realized outcome ``y_t``
  only becomes known at close ``t + h``. Therefore, at step ``t``, the online ACI
  update only consumes residuals from steps ``<= t - h``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np


def cqr_nonconformity_score(y_true: np.ndarray, q_low: np.ndarray, q_high: np.ndarray) -> np.ndarray:
    """Signed CQR nonconformity score: positive when y falls outside [q_low, q_high]."""
    return np.maximum(q_low - y_true, y_true - q_high)


@dataclass
class ConformalResult:
    calibrated_quantiles: np.ndarray   # (N, 3) [q_lo_cal, q50, q_hi_cal]
    margins: np.ndarray                # (N,) adaptive margin Q_t added to both sides
    alphas: np.ndarray                 # (N,) adaptive miscoverage level alpha_t
    raw_coverage_pct: float
    cal_coverage_pct: float
    raw_avg_width: float
    cal_avg_width: float


def adaptive_conformal_calibrate(
    q_val: np.ndarray,
    y_val: np.ndarray,
    q_test: np.ndarray,
    y_test: np.ndarray,
    alpha: float = 0.20,
    gamma: float = 0.05,
    horizon: int = 5,
    window: int = 120,
) -> ConformalResult:
    """Apply strictly causal online ACI-CQR calibration to test quantile intervals.

    Args:
        q_val: Validation quantile predictions ``(N_val, 3)``.
        y_val: Validation realized targets ``(N_val,)``.
        q_test: Test quantile predictions ``(N_test, 3)``.
        y_test: Test realized targets ``(N_test,)`` (consumed ONLY after ``horizon`` lag!).
        alpha: Target miscoverage rate (``0.20`` -> nominal 80% coverage).
        gamma: ACI step size controlling adaptation speed to regime shifts.
        horizon: Forecast horizon in trading days (enforces causal feedback delay).
        window: Rolling buffer size of realized nonconformity scores.
    """
    qv = np.asarray(q_val, dtype=np.float64)
    yv = np.asarray(y_val, dtype=np.float64).ravel()
    qt = np.asarray(q_test, dtype=np.float64)
    yt = np.asarray(y_test, dtype=np.float64).ravel()

    valid_v = np.isfinite(yv) & np.all(np.isfinite(qv), axis=1)
    init_scores = cqr_nonconformity_score(yv[valid_v], qv[valid_v, 0], qv[valid_v, 2])
    score_buf: List[float] = list(init_scores[-window:]) if init_scores.size > 0 else [0.0]

    n_test = len(yt)
    delay = max(1, int(horizon))
    alpha_t = float(alpha)
    margins = np.zeros(n_test, dtype=np.float64)
    alphas = np.zeros(n_test, dtype=np.float64)
    cal_q = qt.copy()

    # Track issued intervals to reveal them ONLY once t + delay arrives
    pending_err: Dict[int, tuple[float, float]] = {}

    for t in range(n_test):
        # 1. Reveal any forecast whose horizon matured on or before close t
        matured_idx = t - delay
        if matured_idx in pending_err:
            score_m, err_m = pending_err.pop(matured_idx)
            if np.isfinite(score_m):
                score_buf.append(score_m)
                if len(score_buf) > window:
                    score_buf.pop(0)
                alpha_t = float(np.clip(alpha_t + gamma * (alpha - err_m), 0.01, 0.99))

        # 2. Compute finite-sample conformal quantile from past realized scores ONLY
        arr = np.asarray(score_buf, dtype=np.float64)
        n_buf = arr.size
        q_level = float(np.clip(np.ceil((n_buf + 1) * (1.0 - alpha_t)) / max(1, n_buf), 0.0, 1.0))
        margin = float(np.quantile(arr, q_level)) if n_buf > 0 else 0.0

        # Ensure margins never invert quantile ordering (q_lo <= q50 <= q_hi)
        eff_lo = min(qt[t, 0] - margin, qt[t, 1] - 1e-4)
        eff_hi = max(qt[t, 2] + margin, qt[t, 1] + 1e-4)
        cal_q[t, 0] = eff_lo
        cal_q[t, 1] = qt[t, 1]
        cal_q[t, 2] = eff_hi
        margins[t] = margin
        alphas[t] = alpha_t

        # 3. Record score/error to be revealed causally at step t + delay
        if np.isfinite(yt[t]):
            sc = float(cqr_nonconformity_score(yt[t], qt[t, 0], qt[t, 2]))
            err = 1.0 if (yt[t] < eff_lo or yt[t] > eff_hi) else 0.0
            pending_err[t] = (sc, err)

    mask = np.isfinite(yt)
    raw_cov = float(np.mean((yt[mask] >= qt[mask, 0]) & (yt[mask] <= qt[mask, 2])) * 100.0) if np.any(mask) else 0.0
    cal_cov = float(np.mean((yt[mask] >= cal_q[mask, 0]) & (yt[mask] <= cal_q[mask, 2])) * 100.0) if np.any(mask) else 0.0
    raw_w = float(np.mean(qt[mask, 2] - qt[mask, 0])) if np.any(mask) else 0.0
    cal_w = float(np.mean(cal_q[mask, 2] - cal_q[mask, 0])) if np.any(mask) else 0.0

    return ConformalResult(
        calibrated_quantiles=cal_q,
        margins=margins,
        alphas=alphas,
        raw_coverage_pct=raw_cov,
        cal_coverage_pct=cal_cov,
        raw_avg_width=raw_w,
        cal_avg_width=cal_w,
    )


def fit_conformal_margin(q_val: np.ndarray, y_val: np.ndarray, alpha: float = 0.20) -> float:
    """Compute a single static split-CQR margin from validation residuals (for live inference)."""
    qv = np.asarray(q_val, dtype=np.float64)
    yv = np.asarray(y_val, dtype=np.float64).ravel()
    valid = np.isfinite(yv) & np.all(np.isfinite(qv), axis=1)
    if not np.any(valid):
        return 0.0
    scores = cqr_nonconformity_score(yv[valid], qv[valid, 0], qv[valid, 2])
    n = scores.size
    q_level = float(np.clip(np.ceil((n + 1) * (1.0 - alpha)) / n, 0.0, 1.0))
    return float(np.quantile(scores, q_level))
