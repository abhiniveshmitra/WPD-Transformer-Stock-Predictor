"""Turnover-aware cross-sectional portfolio construction.

Implements two institutional techniques to reclaim transaction-cost drag:
  1. Rank-hysteresis (no-trade buffer): enter longs in top ``enter_frac``, keep holding
     existing longs until rank drops below ``exit_frac`` (symmetric for shorts).
  2. Mean-variance turnover-penalized optimizer: Ledoit-Wolf shrinkage covariance +
     SLSQP maximizing  alpha^T w - 0.5 * risk_aversion * w^T Sigma w - to_penalty * ||w - w_prev||_1
     subject to dollar neutrality, gross leverage cap, and single-name position cap.
"""

from __future__ import annotations

import math
from typing import Dict, List

import numpy as np
from scipy.optimize import minimize
from sklearn.covariance import LedoitWolf


def compute_hysteresis_weights(
    tickers: np.ndarray,
    preds: np.ndarray,
    prev_weights: Dict[str, float],
    enter_frac: float = 0.20,
    exit_frac: float = 0.35,
    long_only: bool = False,
) -> Dict[str, float]:
    """Dollar-neutral (or long-only) weights with rank-hysteresis no-trade buffers."""
    n = len(tickers)
    if n == 0:
        return {}
    k_enter = max(1, int(math.floor(n * enter_frac)))
    k_exit = max(k_enter, min(n // 2 if not long_only else n, int(math.ceil(n * exit_frac))))

    order = np.argsort(preds)  # ascending: lowest first, highest last
    rank_desc = {str(tickers[order[n - 1 - r]]): r for r in range(n)}
    rank_asc = {str(tickers[order[r]]): r for r in range(n)}

    prev_longs = {t for t, w in prev_weights.items() if w > 1e-8 and t in rank_desc}
    prev_shorts = {t for t, w in prev_weights.items() if w < -1e-8 and t in rank_asc}

    # Retain incumbents inside exit buffer, then fill remaining slots from top enter ranks
    chosen_longs = [t for t in sorted(prev_longs, key=lambda t: rank_desc[t]) if rank_desc[t] < k_exit]
    chosen_longs = chosen_longs[:k_enter]
    for i in range(n - 1, -1, -1):
        if len(chosen_longs) >= k_enter:
            break
        t = str(tickers[order[i]])
        if t not in chosen_longs:
            chosen_longs.append(t)

    if long_only:
        w_l = 1.0 / max(1, len(chosen_longs))
        return {t: w_l for t in chosen_longs}

    chosen_shorts = [
        t for t in sorted(prev_shorts, key=lambda t: rank_asc[t])
        if rank_asc[t] < k_exit and t not in chosen_longs
    ]
    chosen_shorts = chosen_shorts[:k_enter]
    for i in range(n):
        if len(chosen_shorts) >= k_enter:
            break
        t = str(tickers[order[i]])
        if t not in chosen_shorts and t not in chosen_longs:
            chosen_shorts.append(t)

    weights: Dict[str, float] = {}
    if chosen_longs and chosen_shorts:
        w_l = 0.5 / len(chosen_longs)
        w_s = -0.5 / len(chosen_shorts)
        for t in chosen_longs:
            weights[t] = w_l
        for t in chosen_shorts:
            weights[t] = w_s
    else:
        d_p = preds - np.mean(preds)
        denom = float(np.sum(np.abs(d_p)))
        if denom > 1e-10:
            for t, w in zip(tickers, d_p / denom):
                weights[str(t)] = float(w)
    return weights


def optimize_turnover_aware_weights(
    tickers: np.ndarray,
    alpha_scores: np.ndarray,
    prev_weights: Dict[str, float],
    hist_returns: np.ndarray,
    risk_aversion: float = 10.0,
    turnover_penalty: float = 0.002,
    max_weight: float = 0.20,
    long_only: bool = False,
) -> Dict[str, float]:
    """Solve Ledoit-Wolf mean-variance optimization with smooth L1 turnover penalty.

    Args:
        tickers: Array of ticker symbols ``(N,)``.
        alpha_scores: Expected relative return scores ``(N,)``.
        prev_weights: Previous portfolio weights dict.
        hist_returns: Strictly causal trailing return matrix ``(T_hist, N)``.
        risk_aversion: Variance penalty multiplier.
        turnover_penalty: Per-unit L1 turnover cost penalty.
        max_weight: Per-asset absolute weight cap.
        long_only: If True, enforce ``w >= 0`` and ``sum(w) == 1``; else dollar-neutral.
    """
    n = len(tickers)
    if n < 3:
        return compute_hysteresis_weights(tickers, alpha_scores, prev_weights, long_only=long_only)

    a = np.asarray(alpha_scores, dtype=np.float64)
    a = np.nan_to_num(a, nan=0.0)
    a_std = float(np.std(a))
    if a_std < 1e-10:
        return dict(prev_weights)
    # Normalize alpha scale to realistic daily bps units so risk & turnover penalties are well-scaled
    a_scaled = ((a - np.mean(a)) / a_std) * 0.001

    w_prev = np.array([prev_weights.get(str(t), 0.0) for t in tickers], dtype=np.float64)

    # Causal Ledoit-Wolf shrinkage covariance on trailing returns
    if hist_returns.shape[0] >= max(20, n + 5):
        clean_ret = np.nan_to_num(hist_returns, nan=0.0, posinf=0.0, neginf=0.0)
        try:
            sigma = LedoitWolf().fit(clean_ret).covariance_
        except Exception:
            sigma = np.cov(clean_ret, rowvar=False) + np.eye(n) * 1e-4
    else:
        sigma = np.eye(n) * (0.015**2)
    sigma = 0.5 * (sigma + sigma.T) + np.eye(n) * 1e-6

    eps_l1 = 1e-4
    cap = max(max_weight, 1.0 / max(1, n) + 0.02)

    def objective(w: np.ndarray) -> float:
        dw = w - w_prev
        l1_smooth = float(np.sum(np.sqrt(dw * dw + eps_l1**2)))
        return float(-a_scaled @ w + 0.5 * risk_aversion * (w @ sigma @ w) + turnover_penalty * l1_smooth)

    def grad(w: np.ndarray) -> np.ndarray:
        dw = w - w_prev
        l1_g = dw / np.sqrt(dw * dw + eps_l1**2)
        return -a_scaled + risk_aversion * (sigma @ w) + turnover_penalty * l1_g

    if long_only:
        bounds = [(0.0, cap)] * n
        constraints = [{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}]
        w0 = np.full(n, 1.0 / n)
    else:
        bounds = [(-cap, cap)] * n
        constraints = [
            {"type": "eq", "fun": lambda w: float(np.sum(w))},
            {"type": "ineq", "fun": lambda w: float(1.0 - np.sum(np.sqrt(w * w + 1e-8)))},
        ]
        w0 = np.clip(w_prev, -cap, cap)
        w0 = w0 - np.mean(w0)

    res = minimize(
        objective,
        w0,
        jac=grad,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"maxiter": 100, "ftol": 1e-8},
    )
    w_opt = res.x if res.success and np.all(np.isfinite(res.x)) else w0
    if long_only:
        w_opt = np.clip(w_opt, 0.0, cap)
        s = float(np.sum(w_opt))
        w_opt = w_opt / s if s > 1e-8 else np.full(n, 1.0 / n)
    else:
        w_opt = w_opt - np.mean(w_opt)
        gross = float(np.sum(np.abs(w_opt)))
        if gross > 1.0:
            w_opt = w_opt / gross
    return {str(t): float(w) for t, w in zip(tickers, w_opt)}
