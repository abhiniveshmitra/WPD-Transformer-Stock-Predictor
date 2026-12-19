"""Tests for purged walk-forward CV splits and institutional backtest metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd

from wpd_transformer.backtest import (
    backtest_cross_sectional,
    backtest_single_asset,
    compute_max_drawdown,
    deflated_sharpe_ratio,
    evaluate_forecast_metrics,
    newey_west_tstat,
    probabilistic_sharpe_ratio,
)
from wpd_transformer.config import BacktestConfig, CVConfig
from wpd_transformer.dataset import make_walk_forward_splits


def test_purged_walk_forward_splits_no_overlap_and_exact_gaps() -> None:
    dates = pd.bdate_range("2018-01-01", periods=1200)
    cv_cfg = CVConfig(n_splits=3, min_train_days=500, val_ratio=0.2, test_days=180, embargo_days=5)
    max_h = 20
    splits = make_walk_forward_splits(dates, cv_cfg, max_horizon=max_h)
    assert len(splits) == 3

    date_pos = {d: i for i, d in enumerate(dates)}
    seen_test: set[pd.Timestamp] = set()
    for s in splits:
        # Train -> Val purge gap >= max_h
        assert date_pos[s.val_dates[0]] - date_pos[s.train_dates[-1]] >= max_h + 1
        # Val -> Test purge + embargo gap
        assert date_pos[s.test_dates[0]] - date_pos[s.val_dates[-1]] >= max_h + cv_cfg.embargo_days + 1
        # Disjoint test folds
        overlap = seen_test.intersection(set(s.test_dates))
        assert not overlap
        seen_test.update(s.test_dates)


def test_single_asset_backtest_tc_drag_and_oracle() -> None:
    rng = np.random.default_rng(0)
    n = 300
    dates = pd.bdate_range("2022-01-01", periods=n)
    rets = rng.normal(0.0005, 0.015, size=n)
    dvol = np.full(n, 0.015)

    # Zero predictions => flat cash => 0 return & 0 drawdown
    cfg_zero = BacktestConfig(transaction_cost_bps=10.0, slippage_bps=5.0, rebalance_every=1, signal_smoothing=1.0)
    res_flat = backtest_single_asset(dates, np.zeros(n), rets, dvol, cfg_zero, name="Flat")
    assert abs(res_flat.metrics["Final_Return"]) < 1e-12
    assert abs(res_flat.metrics["Max_Drawdown"]) < 1e-12

    # Oracle predictions strictly beat random and pay positive TC drag vs gross
    res_oracle = backtest_single_asset(dates, rets, rets, dvol, cfg_zero, name="Oracle", y_true_horizon=rets)
    assert res_oracle.metrics["Sharpe"] > 3.0
    assert res_oracle.metrics["Gross_Sharpe"] > res_oracle.metrics["Sharpe"]
    assert res_oracle.metrics["Total_TC_Drag"] > 0.0


def test_cross_sectional_backtest_runs_and_computes_rank_ic() -> None:
    rng = np.random.default_rng(42)
    dates = pd.bdate_range("2023-01-01", periods=100)
    tickers = [f"T{i:02d}" for i in range(15)]
    rows = []
    for d in dates:
        signal = rng.normal(size=len(tickers))
        nxt = 0.003 * signal + rng.normal(0.0, 0.01, size=len(tickers))
        for t, s, r in zip(tickers, signal, nxt):
            rows.append({"Date": d, "Ticker": t, "pred": s, "y_model": r, "next_day_ret": r})
    df = pd.DataFrame(rows)
    cfg = BacktestConfig(top_k_frac=0.2, rebalance_every=5, transaction_cost_bps=5.0, slippage_bps=2.0)
    res = backtest_cross_sectional(df, "pred", cfg, name="Oracle-CS")
    assert res.metrics["Mean_Rank_IC"] > 0.15
    assert res.metrics["Sharpe"] > 1.0
    assert 0.5 < res.metrics["PSR"] <= 1.0
    assert 0.0 <= res.metrics["DSR"] <= 1.0


def test_stats_helpers() -> None:
    eq = np.array([1.0, 1.2, 1.0, 0.6, 0.9, 1.3])
    mdd, dur = compute_max_drawdown(eq)
    assert abs(mdd - (0.6 / 1.2 - 1.0)) < 1e-8
    assert dur == 3

    rng = np.random.default_rng(1)
    pos = rng.normal(0.01, 0.01, size=500)
    t_stat, p_val = newey_west_tstat(pos)
    assert t_stat > 5.0 and p_val < 1e-5
    assert probabilistic_sharpe_ratio(pos) > 0.99
    assert deflated_sharpe_ratio(pos, n_trials=10) <= probabilistic_sharpe_ratio(pos)

    yt = rng.normal(size=100)
    yp = yt * 0.6 + rng.normal(0.0, 0.5, size=100)
    q = np.column_stack([yp - 1.2, yp, yp + 1.2])
    fc = evaluate_forecast_metrics(yt, yp, y_quantiles=q)
    assert fc["Spearman_IC"] > 0.4
    assert 50.0 < fc["PI80_Coverage_pct"] <= 100.0
