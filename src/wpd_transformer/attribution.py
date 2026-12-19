"""Factor attribution (OLS with Newey-West HAC SEs) and market-regime breakdown."""

from __future__ import annotations

import math
from typing import Dict, Optional

import numpy as np
import pandas as pd
from scipy.stats import norm

TRADING_DAYS = 252.0


def _newey_west_cov(X: np.ndarray, resid: np.ndarray, max_lag: Optional[int] = None) -> np.ndarray:
    """Compute Newey-West HAC covariance matrix for OLS coefficients."""
    n, k = X.shape
    lag = max_lag if max_lag is not None else max(1, int(math.floor(4.0 * (n / 100.0) ** (2.0 / 9.0))))
    lag = min(lag, n - 1)
    bread = np.linalg.pinv(X.T @ X)
    scores = X * resid[:, None]  # (n, k)
    meat = scores.T @ scores
    for l in range(1, lag + 1):
        w = 1.0 - l / (lag + 1.0)
        gamma = scores[l:].T @ scores[:-l]
        meat = meat + w * (gamma + gamma.T)
    return bread @ meat @ bread


def build_proxy_factors(
    macro_df: pd.DataFrame,
    dates: pd.DatetimeIndex,
    rf_daily: Optional[pd.Series] = None,
    sector_etf_close: Optional[pd.Series] = None,
) -> pd.DataFrame:
    """Construct daily excess-return proxy factors from free yfinance macro series."""
    idx = pd.DatetimeIndex(dates).normalize()
    if macro_df is None or macro_df.empty:
        return pd.DataFrame(index=idx)
    union = macro_df.index.union(idx).sort_values()
    m = macro_df.reindex(union).ffill().reindex(idx)

    rf = (
        rf_daily.reindex(idx).ffill().fillna(0.0).to_numpy(dtype=np.float64)
        if rf_daily is not None
        else np.zeros(len(idx), dtype=np.float64)
    )
    fac = pd.DataFrame(index=idx)
    if "SPY" in m.columns:
        spy_r = m["SPY"].pct_change().fillna(0.0).to_numpy(dtype=np.float64)
        fac["MKT_RF"] = spy_r - rf
        if "QQQ" in m.columns:
            qqq_r = m["QQQ"].pct_change().fillna(0.0).to_numpy(dtype=np.float64)
            fac["TECH_MINUS_MKT"] = qqq_r - spy_r
        if sector_etf_close is not None:
            sec_s = sector_etf_close.reindex(union).ffill().reindex(idx)
            fac["SECTOR_EX"] = sec_s.pct_change().fillna(0.0).to_numpy(dtype=np.float64) - spy_r
    if "TLT" in m.columns:
        fac["BONDS_RF"] = m["TLT"].pct_change().fillna(0.0).to_numpy(dtype=np.float64) - rf
        if "HYG" in m.columns:
            hyg_r = m["HYG"].pct_change().fillna(0.0).to_numpy(dtype=np.float64)
            fac["CREDIT"] = hyg_r - m["TLT"].pct_change().fillna(0.0).to_numpy(dtype=np.float64)
    return fac.fillna(0.0)


def run_factor_attribution(
    strategy_returns: pd.Series,
    factors: pd.DataFrame,
    rf_daily: Optional[pd.Series] = None,
) -> Dict[str, object]:
    """Regress daily strategy excess returns on proxy factors using Newey-West HAC SEs."""
    sr = strategy_returns.dropna().copy()
    if len(sr) < 20 or factors is None or factors.empty:
        return {}
    aligned = factors.reindex(sr.index).fillna(0.0)
    # Drop zero-variance factors
    keep_cols = [c for c in aligned.columns if float(aligned[c].std()) > 1e-10]
    if not keep_cols:
        return {}
    F = aligned[keep_cols].to_numpy(dtype=np.float64)
    y = sr.to_numpy(dtype=np.float64)
    if rf_daily is not None:
        rf = rf_daily.reindex(sr.index).ffill().fillna(0.0).to_numpy(dtype=np.float64)
        y = y - rf

    n = len(y)
    X = np.column_stack([np.ones(n), F])
    beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    cov = _newey_west_cov(X, resid)
    se = np.sqrt(np.maximum(np.diag(cov), 1e-18))
    t_stats = beta / se
    p_vals = 2.0 * (1.0 - norm.cdf(np.abs(t_stats)))

    ss_res = float(np.sum(resid**2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else 0.0

    betas = {col: float(beta[i + 1]) for i, col in enumerate(keep_cols)}
    beta_tstats = {col: float(t_stats[i + 1]) for i, col in enumerate(keep_cols)}
    ann_alpha = float(beta[0] * TRADING_DAYS)
    idio_vol = float(np.std(resid, ddof=1) * math.sqrt(TRADING_DAYS))
    info_ratio = float(ann_alpha / idio_vol) if idio_vol > 1e-10 else 0.0

    return {
        "Ann_Alpha": ann_alpha,
        "Alpha_NW_tstat": float(t_stats[0]),
        "Alpha_pval": float(p_vals[0]),
        "Information_Ratio": info_ratio,
        "Idio_Vol": idio_vol,
        "Factor_R2": r2,
        "Betas": betas,
        "Beta_tstats": beta_tstats,
    }


def compute_regime_breakdown(
    strategy_returns: pd.Series,
    macro_df: pd.DataFrame,
    rf_daily: Optional[pd.Series] = None,
) -> Dict[str, Dict[str, float]]:
    """Evaluate strategy Sharpe & return across Bull/Bear and Low/High-VIX regimes (causal)."""
    sr = strategy_returns.dropna()
    if len(sr) < 40 or macro_df is None or macro_df.empty:
        return {}
    idx = sr.index
    union = macro_df.index.union(idx).sort_values()
    m = macro_df.reindex(union).ffill().reindex(idx)
    rf = rf_daily.reindex(idx).ffill().fillna(0.0) if rf_daily is not None else pd.Series(0.0, index=idx)
    ex = sr - rf

    def _stats(mask: pd.Series) -> Dict[str, float]:
        sub = ex[mask.fillna(False)]
        if len(sub) < 10:
            return {"n_days": float(len(sub)), "Sharpe": 0.0, "Ann_Return": 0.0}
        sd = float(sub.std(ddof=1))
        sh = float(sub.mean() / sd * math.sqrt(TRADING_DAYS)) if sd > 1e-12 else 0.0
        return {
            "n_days": float(len(sub)),
            "Sharpe": sh,
            "Ann_Return": float(sub.mean() * TRADING_DAYS),
        }

    out: Dict[str, Dict[str, float]] = {}
    if "SPY" in m.columns:
        # Causal trailing 63d market return defines bull vs bear regime at close t (shifted 1d for strictness)
        spy_63 = m["SPY"].pct_change(63).shift(1)
        out["Bull_Mkt_63d"] = _stats(spy_63 >= 0.0)
        out["Bear_Mkt_63d"] = _stats(spy_63 < 0.0)
    if "VIX" in m.columns:
        vix_lag = m["VIX"].shift(1)
        med = float(vix_lag.median())
        out["Low_VIX"] = _stats(vix_lag < med)
        out["High_VIX"] = _stats(vix_lag >= med)
    return out
