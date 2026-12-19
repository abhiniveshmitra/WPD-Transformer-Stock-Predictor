"""Institutional-grade backtesting, statistical inference, and forecast evaluation.

Key fixes & upgrades over v1:
  - Explicit transaction costs (bps), slippage (bps), and short borrow fees (annual bps).
  - Position sizing via volatility targeting, signal deadzone (anti-whipsaw), EMA smoothing,
    and optional rebalance cadence aligned to the forecast horizon.
  - Proper Sharpe ratio: ``mean(daily_excess_ret) / std(daily_excess_ret) * sqrt(252)``.
  - Safe compounding/annualization (never produces complex numbers when equity <= 0).
  - Statistical rigor: Newey-West-adjusted IC t-stat & p-value, Probabilistic Sharpe Ratio (PSR),
    and Deflated Sharpe Ratio (DSR, Bailey & López de Prado, 2014).
  - Probabilistic metrics: Pinball loss & empirical 80% prediction interval coverage (PI80).
  - Both single-asset time-series backtesting AND cross-sectional long/short portfolio backtesting.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, norm, pearsonr, skew, spearmanr
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

from wpd_transformer.config import BacktestConfig
from wpd_transformer.portfolio import compute_hysteresis_weights, optimize_turnover_aware_weights

TRADING_DAYS = 252.0


@dataclass
class BacktestResult:
    name: str
    metrics: Dict[str, float]
    equity_df: pd.DataFrame  # indexed by Date: Strategy_Return, Benchmark_Return, Cum_Strategy, Cum_Benchmark, Drawdown, Position, Turnover


def compute_max_drawdown(cum_equity: np.ndarray) -> Tuple[float, int]:
    """Return (max_drawdown_negative, max_drawdown_duration_days)."""
    eq = np.asarray(cum_equity, dtype=np.float64)
    if eq.size == 0:
        return 0.0, 0
    running_max = np.maximum.accumulate(eq)
    dd = np.where(running_max > 0, eq / running_max - 1.0, -1.0)
    max_dd = float(np.min(dd))

    max_dur = 0
    cur_dur = 0
    for val in dd:
        if val < -1e-12:
            cur_dur += 1
            max_dur = max(max_dur, cur_dur)
        else:
            cur_dur = 0
    return max_dd, max_dur


def newey_west_tstat(x: np.ndarray, max_lag: Optional[int] = None) -> Tuple[float, float]:
    """Compute Newey-West HAC t-statistic and two-sided p-value for H0: mean(x) = 0."""
    arr = np.asarray(x, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = arr.size
    if n < 10:
        return 0.0, 1.0
    mu = float(np.mean(arr))
    resid = arr - mu
    lag = max_lag if max_lag is not None else max(1, int(math.floor(4.0 * (n / 100.0) ** (2.0 / 9.0))))
    lag = min(lag, n - 1)

    gamma0 = float(np.dot(resid, resid) / n)
    nw_var = gamma0
    for l in range(1, lag + 1):
        cov = float(np.dot(resid[l:], resid[:-l]) / n)
        weight = 1.0 - l / (lag + 1.0)
        nw_var += 2.0 * weight * cov
    if nw_var <= 1e-18:
        return 0.0, 1.0
    se = math.sqrt(nw_var / n)
    t_stat = mu / se
    p_val = float(2.0 * (1.0 - norm.cdf(abs(t_stat))))
    return float(t_stat), p_val


def probabilistic_sharpe_ratio(
    returns: np.ndarray,
    benchmark_sr_daily: float = 0.0,
) -> float:
    """Probabilistic Sharpe Ratio (Bailey & López de Prado, 2012) in [0, 1]."""
    r = np.asarray(returns, dtype=np.float64)
    r = r[np.isfinite(r)]
    n = r.size
    if n < 10 or np.std(r) < 1e-12:
        return 0.5
    sr = float(np.mean(r) / np.std(r, ddof=1))
    sk = float(skew(r))
    ku = float(kurtosis(r, fisher=False))  # Pearson kurtosis (normal = 3)
    denom_sq = max(1e-8, 1.0 - sk * sr + ((ku - 1.0) / 4.0) * sr**2)
    z = (sr - benchmark_sr_daily) * math.sqrt(n - 1) / math.sqrt(denom_sq)
    return float(norm.cdf(z))


def deflated_sharpe_ratio(returns: np.ndarray, n_trials: int = 5) -> float:
    """Deflated Sharpe Ratio accounting for multiple-testing bias over ``n_trials``."""
    r = np.asarray(returns, dtype=np.float64)
    r = r[np.isfinite(r)]
    n = r.size
    if n < 10 or np.std(r) < 1e-12:
        return 0.5
    euler_gamma = 0.5772156649
    nt = max(2, int(n_trials))
    sr_std = 1.0 / math.sqrt(max(1, n - 1))
    z_max = (1.0 - euler_gamma) * norm.ppf(1.0 - 1.0 / nt) + euler_gamma * norm.ppf(
        1.0 - 1.0 / (nt * math.e)
    )
    sr_star = sr_std * z_max
    return probabilistic_sharpe_ratio(r, benchmark_sr_daily=sr_star)


def evaluate_forecast_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_quantiles: Optional[np.ndarray] = None,
    quantiles: Sequence[float] = (0.1, 0.5, 0.9),
    horizon_lag: int = 1,
) -> Dict[str, float]:
    """Compute regression, ranking (IC), directional, and probabilistic forecast metrics."""
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    yp = np.asarray(y_pred, dtype=np.float64).ravel()
    mask = np.isfinite(yt) & np.isfinite(yp)
    yt, yp = yt[mask], yp[mask]
    if yt.size < 5:
        return {}

    mae = float(np.mean(np.abs(yt - yp)))
    rmse = float(np.sqrt(np.mean((yt - yp) ** 2)))
    ss_res = float(np.sum((yt - yp) ** 2))
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else 0.0

    ic_pearson = float(pearsonr(yt, yp).statistic) if np.std(yp) > 1e-10 and np.std(yt) > 1e-10 else 0.0
    ic_spearman = float(spearmanr(yt, yp).statistic) if np.std(yp) > 1e-10 and np.std(yt) > 1e-10 else 0.0

    y_bin = (yt > 0).astype(int)
    p_bin = (yp > 0).astype(int)
    dir_acc = float(np.mean(y_bin == p_bin) * 100.0)
    bal_acc = float(balanced_accuracy_score(y_bin, p_bin) * 100.0) if len(np.unique(y_bin)) == 2 else dir_acc
    roc_auc = float(roc_auc_score(y_bin, yp)) if len(np.unique(y_bin)) == 2 and np.std(yp) > 1e-10 else 0.5

    # Approximate product series for Newey-West IC t-stat
    if np.std(yt) > 1e-10 and np.std(yp) > 1e-10:
        z_t = (yt - yt.mean()) / yt.std()
        z_p = (yp - yp.mean()) / yp.std()
        ic_tstat, ic_pval = newey_west_tstat(z_t * z_p, max_lag=max(1, horizon_lag))
    else:
        ic_tstat, ic_pval = 0.0, 1.0

    out = {
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2,
        "Pearson_IC": ic_pearson,
        "Spearman_IC": ic_spearman,
        "IC_NW_tstat": ic_tstat,
        "IC_pval": ic_pval,
        "Dir_Accuracy_pct": dir_acc,
        "Balanced_Accuracy_pct": bal_acc,
        "ROC_AUC": roc_auc,
    }

    if y_quantiles is not None and len(quantiles) == 3:
        yq = np.asarray(y_quantiles, dtype=np.float64)[mask]
        qs = np.asarray(list(quantiles), dtype=np.float64).reshape(1, -1)
        diff = yt[:, None] - yq
        pb = float(np.mean(np.maximum(qs * diff, (qs - 1.0) * diff)))
        cov80 = float(np.mean((yt >= yq[:, 0]) & (yt <= yq[:, 2])) * 100.0)
        width = float(np.mean(yq[:, 2] - yq[:, 0]))
        out["Pinball_Loss"] = pb
        out["PI80_Coverage_pct"] = cov80
        out["PI80_Width"] = width

    return out


def compute_portfolio_metrics(
    strat_returns: np.ndarray,
    bench_returns: np.ndarray,
    turnover: np.ndarray,
    n_trials: int = 5,
    rf_daily: float | np.ndarray = 0.0,
) -> Dict[str, float]:
    """Compute comprehensive annualized risk-return & statistical significance metrics."""
    sr = np.asarray(strat_returns, dtype=np.float64)
    br = np.asarray(bench_returns, dtype=np.float64)
    to = np.asarray(turnover, dtype=np.float64)
    n = sr.size
    if n < 2:
        return {}

    cum_s = np.cumprod(np.maximum(1.0 + sr, 1e-6))
    cum_b = np.cumprod(np.maximum(1.0 + br, 1e-6))
    final_s = float(cum_s[-1] - 1.0)
    final_b = float(cum_b[-1] - 1.0)

    ann_s = float(cum_s[-1] ** (TRADING_DAYS / n) - 1.0)
    ann_b = float(cum_b[-1] ** (TRADING_DAYS / n) - 1.0)
    vol_s = float(np.std(sr, ddof=1) * math.sqrt(TRADING_DAYS))
    vol_b = float(np.std(br, ddof=1) * math.sqrt(TRADING_DAYS))

    rf_arr = np.asarray(rf_daily, dtype=np.float64) if np.ndim(rf_daily) > 0 else float(rf_daily)
    ex_s = sr - rf_arr
    ex_b = br - rf_arr
    sharpe_s = float(np.mean(ex_s) / np.std(ex_s, ddof=1) * math.sqrt(TRADING_DAYS)) if np.std(ex_s, ddof=1) > 1e-12 else 0.0
    sharpe_b = float(np.mean(ex_b) / np.std(ex_b, ddof=1) * math.sqrt(TRADING_DAYS)) if np.std(ex_b, ddof=1) > 1e-12 else 0.0

    downside = np.minimum(ex_s, 0.0)
    down_std = math.sqrt(float(np.mean(downside**2))) * math.sqrt(TRADING_DAYS)
    sortino = float(np.mean(ex_s) * TRADING_DAYS / down_std) if down_std > 1e-12 else 0.0

    max_dd_s, max_dd_dur_s = compute_max_drawdown(cum_s)
    max_dd_b, _ = compute_max_drawdown(cum_b)
    calmar = float(ann_s / abs(max_dd_s)) if abs(max_dd_s) > 1e-8 else 0.0

    gains = float(np.sum(sr[sr > 0]))
    losses = float(-np.sum(sr[sr < 0]))
    profit_factor = gains / losses if losses > 1e-12 else (float("inf") if gains > 0 else 0.0)
    win_rate = float(np.mean(sr > 0) * 100.0)
    avg_daily_to = float(np.mean(to))
    ann_to = avg_daily_to * TRADING_DAYS

    psr = probabilistic_sharpe_ratio(ex_s)
    dsr = deflated_sharpe_ratio(ex_s, n_trials=n_trials)
    ret_tstat, ret_pval = newey_west_tstat(ex_s)

    return {
        "Final_Return": final_s,
        "Benchmark_Final_Return": final_b,
        "Ann_Return": ann_s,
        "Benchmark_Ann_Return": ann_b,
        "Ann_Volatility": vol_s,
        "Benchmark_Ann_Volatility": vol_b,
        "Sharpe": sharpe_s,
        "Benchmark_Sharpe": sharpe_b,
        "Sortino": sortino,
        "Calmar": calmar,
        "Max_Drawdown": max_dd_s,
        "Benchmark_Max_Drawdown": max_dd_b,
        "Max_DD_Duration_days": float(max_dd_dur_s),
        "Profit_Factor": min(profit_factor, 99.9),
        "Win_Rate_pct": win_rate,
        "Avg_Daily_Turnover": avg_daily_to,
        "Ann_Turnover": ann_to,
        "PSR": psr,
        "DSR": dsr,
        "Ret_NW_tstat": ret_tstat,
        "Ret_pval": ret_pval,
    }


def backtest_single_asset(
    dates: pd.DatetimeIndex,
    predictions: np.ndarray,
    next_day_returns: np.ndarray,
    daily_vol: np.ndarray,
    cfg: BacktestConfig,
    name: str = "Strategy",
    y_true_horizon: Optional[np.ndarray] = None,
    y_quantiles: Optional[np.ndarray] = None,
    signal_scale: Optional[float] = None,
    horizon_lag: int = 1,
    n_trials: int = 5,
    rf_daily: Optional[np.ndarray] = None,
) -> BacktestResult:
    """Backtest a single-ticker trading strategy on realized next-day simple returns.

    Signal at close t sets position held from close t to close t+1 (strictly causal!).
    """
    preds = np.asarray(predictions, dtype=np.float64).ravel()
    rets = np.asarray(next_day_returns, dtype=np.float64).ravel()
    vols = np.clip(np.asarray(daily_vol, dtype=np.float64).ravel(), 0.002, 0.25)
    idx = pd.DatetimeIndex(dates)

    # Normalize signal strength using training/validation scale (passed in) — avoids future leak
    scale = signal_scale if (signal_scale is not None and signal_scale > 1e-8) else max(float(np.std(preds)), 1e-6)
    z_sig = preds / scale

    # Deadzone to filter noisy micro-signals and cut whipsaw turnover
    raw_sig = np.where(np.abs(z_sig) >= cfg.signal_deadzone, np.tanh(z_sig), 0.0)
    if cfg.long_only:
        raw_sig = np.maximum(raw_sig, 0.0)

    # Volatility targeting: scale leverage inversely with causal realized vol
    target_daily_vol = cfg.target_volatility / math.sqrt(TRADING_DAYS)
    vol_scalar = np.clip(target_daily_vol / vols, 0.1, cfg.max_leverage)
    target_pos = np.clip(raw_sig * vol_scalar, -cfg.max_leverage, cfg.max_leverage)

    # Apply rebalance cadence + EMA position smoothing
    positions = np.zeros_like(target_pos)
    cur_pos = 0.0
    alpha = float(np.clip(cfg.signal_smoothing, 0.05, 1.0))
    reb = max(1, int(cfg.rebalance_every))
    for i in range(len(target_pos)):
        if i % reb == 0:
            cur_pos = alpha * target_pos[i] + (1.0 - alpha) * cur_pos
        positions[i] = cur_pos

    # Transaction cost, slippage, and short borrow drag
    cost_rate = (cfg.transaction_cost_bps + cfg.slippage_bps) * 1e-4
    short_daily_fee = (cfg.short_borrow_bps_annual * 1e-4) / TRADING_DAYS

    prev_pos = np.concatenate([[0.0], positions[:-1]])
    turnover = np.abs(positions - prev_pos)
    gross_ret = positions * rets
    tc_cost = turnover * cost_rate
    borrow_cost = np.maximum(-positions, 0.0) * short_daily_fee
    net_ret = gross_ret - tc_cost - borrow_cost

    cum_strat = np.cumprod(np.maximum(1.0 + net_ret, 1e-6))
    cum_bench = np.cumprod(np.maximum(1.0 + rets, 1e-6))
    running_max = np.maximum.accumulate(cum_strat)
    drawdown = cum_strat / np.maximum(running_max, 1e-8) - 1.0

    # Gross (zero-cost) Sharpe for transparent cost-impact reporting
    gross_sharpe = (
        float(np.mean(gross_ret) / np.std(gross_ret, ddof=1) * math.sqrt(TRADING_DAYS))
        if len(gross_ret) > 2 and np.std(gross_ret, ddof=1) > 1e-12
        else 0.0
    )

    rf_arg: float | np.ndarray = 0.0 if rf_daily is None else np.asarray(rf_daily, dtype=np.float64)
    metrics = compute_portfolio_metrics(net_ret, rets, turnover, n_trials=n_trials, rf_daily=rf_arg)
    metrics["Gross_Sharpe"] = gross_sharpe
    metrics["Total_TC_Drag"] = float(np.sum(tc_cost + borrow_cost))
    metrics["Avg_Abs_Position"] = float(np.mean(np.abs(positions)))

    if y_true_horizon is not None:
        fc = evaluate_forecast_metrics(
            y_true=y_true_horizon,
            y_pred=preds,
            y_quantiles=y_quantiles,
            horizon_lag=horizon_lag,
        )
        metrics.update(fc)

    eq_df = pd.DataFrame(
        {
            "Strategy_Return": net_ret,
            "Gross_Return": gross_ret,
            "Benchmark_Return": rets,
            "Cum_Strategy": cum_strat,
            "Cum_Benchmark": cum_bench,
            "Drawdown": drawdown,
            "Position": positions,
            "Turnover": turnover,
        },
        index=idx,
    )
    eq_df.index.name = "Date"
    return BacktestResult(name=name, metrics=metrics, equity_df=eq_df)


def backtest_cross_sectional(
    df: pd.DataFrame,
    pred_col: str,
    cfg: BacktestConfig,
    name: str = "Strategy",
    target_col: str = "y_model",
    ret_col: str = "next_day_ret",
    n_trials: int = 5,
    horizon_lag: int = 5,
    rf_daily: Optional[pd.Series] = None,
    return_history_panel: Optional[pd.DataFrame] = None,
) -> BacktestResult:
    """Dollar-neutral (or long-only) cross-sectional top-K/bottom-K portfolio backtest.

    On each rebalance date t, ranks all stocks by ``pred_col``:
      - Long top ``top_k_frac`` equal-weighted (or vol-scaled)
      - Short bottom ``top_k_frac`` equal-weighted (unless ``cfg.long_only=True``)
    Holds positions with explicit turnover costs, slippage, and short borrow fees.
    Benchmark is the equal-weight universe return across all tickers present each day.
    """
    work = df.sort_values(["Date", "Ticker"]).copy()
    dates = pd.DatetimeIndex(sorted(work["Date"].unique()))
    cost_rate = (cfg.transaction_cost_bps + cfg.slippage_bps) * 1e-4
    short_daily_fee = (cfg.short_borrow_bps_annual * 1e-4) / TRADING_DAYS
    reb = max(1, int(cfg.rebalance_every))

    # Pre-group by date for speed
    by_date = {d: g for d, g in work.groupby("Date", sort=True)}
    prev_weights: Dict[str, float] = {}

    daily_net, daily_gross, daily_bench, daily_to, daily_ic = [], [], [], [], []
    for d_idx, d in enumerate(dates):
        g = by_date[d]
        tickers = g["Ticker"].to_numpy()
        preds = g[pred_col].to_numpy(dtype=np.float64)
        rets = g[ret_col].to_numpy(dtype=np.float64)
        ret_map = dict(zip(tickers, rets))

        # Daily cross-sectional rank IC (Spearman)
        if target_col in g.columns and len(g) >= 5:
            tgts = g[target_col].to_numpy(dtype=np.float64)
            if np.std(preds) > 1e-10 and np.std(tgts) > 1e-10:
                ic = float(spearmanr(preds, tgts).statistic)
                if np.isfinite(ic):
                    daily_ic.append(ic)

        if d_idx % reb == 0 or not prev_weights:
            method = cfg.portfolio_method
            if method == "hysteresis":
                new_weights = compute_hysteresis_weights(
                    tickers=tickers,
                    preds=preds,
                    prev_weights=prev_weights,
                    enter_frac=cfg.top_k_frac,
                    exit_frac=cfg.exit_top_frac,
                    long_only=cfg.long_only,
                )
            elif method == "mvo_turnover":
                if return_history_panel is not None:
                    hist_cols = [str(t) for t in tickers if str(t) in return_history_panel.columns]
                    # Strictly causal trailing returns up to date d
                    hist_sub = return_history_panel.loc[:d, hist_cols].tail(120) if hist_cols else pd.DataFrame()
                    # Reorder/align to tickers
                    hist_mat = np.zeros((len(hist_sub), len(tickers)), dtype=np.float64)
                    for i_t, t_sym in enumerate(tickers):
                        if str(t_sym) in hist_sub.columns:
                            hist_mat[:, i_t] = hist_sub[str(t_sym)].to_numpy(dtype=np.float64)
                else:
                    hist_mat = np.zeros((0, len(tickers)), dtype=np.float64)
                new_weights = optimize_turnover_aware_weights(
                    tickers=tickers,
                    alpha_scores=preds,
                    prev_weights=prev_weights,
                    hist_returns=hist_mat,
                    risk_aversion=cfg.mvo_risk_aversion,
                    turnover_penalty=cfg.mvo_turnover_penalty,
                    max_weight=cfg.mvo_max_weight,
                    long_only=cfg.long_only,
                )
            else:
                n_t = len(tickers)
                k = max(1, int(math.floor(n_t * cfg.top_k_frac)))
                order = np.argsort(preds)
                new_weights = {}
                if cfg.long_only:
                    long_idx = order[-k:]
                    w_l = 1.0 / len(long_idx)
                    for i in long_idx:
                        new_weights[str(tickers[i])] = w_l
                else:
                    long_idx = order[-k:]
                    short_idx = order[:k]
                    if len(set(long_idx) & set(short_idx)) == 0:
                        w_l = 0.5 / len(long_idx)
                        w_s = -0.5 / len(short_idx)
                        for i in long_idx:
                            new_weights[str(tickers[i])] = w_l
                        for i in short_idx:
                            new_weights[str(tickers[i])] = w_s
                    else:
                        d_p = preds - np.mean(preds)
                        denom = float(np.sum(np.abs(d_p)))
                        if denom > 1e-10:
                            for t_name, w in zip(tickers, d_p / denom):
                                new_weights[str(t_name)] = float(w)
        else:
            new_weights = dict(prev_weights)

        # Compute turnover across union of tickers
        all_keys = set(prev_weights.keys()) | set(new_weights.keys())
        to = 0.5 * sum(abs(new_weights.get(t, 0.0) - prev_weights.get(t, 0.0)) for t in all_keys)
        gross = sum(w * ret_map.get(t, 0.0) for t, w in new_weights.items())
        short_exp = sum(max(-w, 0.0) for w in new_weights.values())
        net = gross - (2.0 * to * cost_rate) - short_exp * short_daily_fee
        bench = float(np.mean(rets)) if len(rets) > 0 else 0.0

        daily_net.append(net)
        daily_gross.append(gross)
        daily_bench.append(bench)
        daily_to.append(to)
        prev_weights = new_weights

    net_arr = np.asarray(daily_net, dtype=np.float64)
    gross_arr = np.asarray(daily_gross, dtype=np.float64)
    bench_arr = np.asarray(daily_bench, dtype=np.float64)
    to_arr = np.asarray(daily_to, dtype=np.float64)

    cum_s = np.cumprod(np.maximum(1.0 + net_arr, 1e-6))
    cum_b = np.cumprod(np.maximum(1.0 + bench_arr, 1e-6))
    running_max = np.maximum.accumulate(cum_s)
    dd = cum_s / np.maximum(running_max, 1e-8) - 1.0

    rf_arg: float | np.ndarray = (
        rf_daily.reindex(dates).ffill().fillna(0.0).to_numpy(dtype=np.float64)
        if rf_daily is not None
        else 0.0
    )
    metrics = compute_portfolio_metrics(net_arr, bench_arr, to_arr, n_trials=n_trials, rf_daily=rf_arg)
    metrics["Gross_Sharpe"] = (
        float(
            np.mean(gross_arr - rf_arg) / np.std(gross_arr - rf_arg, ddof=1) * math.sqrt(TRADING_DAYS)
        )
        if len(gross_arr) > 2 and np.std(gross_arr - rf_arg, ddof=1) > 1e-12
        else 0.0
    )

    if daily_ic:
        ic_arr = np.asarray(daily_ic, dtype=np.float64)
        mean_ic = float(np.mean(ic_arr))
        std_ic = float(np.std(ic_arr, ddof=1)) if len(ic_arr) > 1 else 0.0
        ic_t, ic_p = newey_west_tstat(ic_arr, max_lag=max(1, horizon_lag))
        metrics["Mean_Rank_IC"] = mean_ic
        metrics["ICIR"] = float(mean_ic / std_ic * math.sqrt(TRADING_DAYS / max(1, horizon_lag))) if std_ic > 1e-10 else 0.0
        metrics["IC_NW_tstat"] = ic_t
        metrics["IC_pval"] = ic_p
        metrics["IC_Positive_pct"] = float(np.mean(ic_arr > 0) * 100.0)

    # Global pooled directional metrics
    if target_col in work.columns:
        fc = evaluate_forecast_metrics(
            work[target_col].to_numpy(dtype=np.float64),
            work[pred_col].to_numpy(dtype=np.float64),
            horizon_lag=horizon_lag,
        )
        metrics["Pooled_Pearson_IC"] = fc.get("Pearson_IC", 0.0)
        metrics["Pooled_Spearman_IC"] = fc.get("Spearman_IC", 0.0)
        metrics["Dir_Accuracy_pct"] = fc.get("Dir_Accuracy_pct", 50.0)
        metrics["ROC_AUC"] = fc.get("ROC_AUC", 0.5)

    eq_df = pd.DataFrame(
        {
            "Strategy_Return": net_arr,
            "Gross_Return": gross_arr,
            "Benchmark_Return": bench_arr,
            "Cum_Strategy": cum_s,
            "Cum_Benchmark": cum_b,
            "Drawdown": dd,
            "Turnover": to_arr,
        },
        index=dates,
    )
    eq_df.index.name = "Date"
    return BacktestResult(name=name, metrics=metrics, equity_df=eq_df)


def print_comparison_table(results: List[BacktestResult], title: str = "Out-of-Sample Walk-Forward Results") -> pd.DataFrame:
    """Print and return a clean comparison DataFrame across models & baselines."""
    rows = []
    for res in results:
        m = res.metrics
        row = {
            "Model": res.name,
            "AnnRet%": m.get("Ann_Return", 0.0) * 100.0,
            "Vol%": m.get("Ann_Volatility", 0.0) * 100.0,
            "Sharpe(Net)": m.get("Sharpe", 0.0),
            "Sharpe(Gross)": m.get("Gross_Sharpe", 0.0),
            "Sortino": m.get("Sortino", 0.0),
            "MaxDD%": m.get("Max_Drawdown", 0.0) * 100.0,
            "RankIC": m.get("Mean_Rank_IC", m.get("Spearman_IC", float("nan"))),
            "DirAcc%": m.get("Dir_Accuracy_pct", float("nan")),
            "PSR": m.get("PSR", 0.5),
            "DSR": m.get("DSR", 0.5),
            "AnnTO": m.get("Ann_Turnover", 0.0),
        }
        if "PI80_Coverage_pct" in m:
            row["PI80%"] = m["PI80_Coverage_pct"]
        rows.append(row)

    table = pd.DataFrame(rows)
    print(f"\n=== {title} ===")
    with pd.option_context("display.max_columns", 20, "display.width", 140):
        print(table.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    return table
