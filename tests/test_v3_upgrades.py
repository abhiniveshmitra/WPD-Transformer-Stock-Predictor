"""Unit & causality tests for all v3.0 upgrades."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from wpd_transformer.attribution import (
    build_proxy_factors,
    compute_regime_breakdown,
    run_factor_attribution,
)
from wpd_transformer.conformal import adaptive_conformal_calibrate, fit_conformal_margin
from wpd_transformer.config import Config, FeatureConfig, ModelConfig, WaveletConfig
from wpd_transformer.cpcv import compute_pbo_cscv, make_cpcv_splits
from wpd_transformer.data import extract_daily_rf_series, make_synthetic_market_data
from wpd_transformer.features import compute_asset_features
from wpd_transformer.models import WPDPatchTransformer
from wpd_transformer.models.baselines import blend_predictions_val_weighted
from wpd_transformer.models.foundation import fit_predict_ar1, predict_momentum_signal
from wpd_transformer.models.learnable_wavelet import LearnableCausalMODWPT
from wpd_transformer.pipeline import run_predict_live
from wpd_transformer.portfolio import compute_hysteresis_weights, optimize_turnover_aware_weights


def test_aci_conformal_improves_undercoverage_and_respects_delay() -> None:
    rng = np.random.default_rng(42)
    y_val = rng.normal(0.0, 2.0, size=200)
    # Deliberately narrow raw intervals (~38% coverage instead of 80%)
    q_val = np.column_stack([np.full(200, -1.0), np.zeros(200), np.full(200, 1.0)])
    y_test = rng.normal(0.0, 2.0, size=300)
    q_test = np.column_stack([np.full(300, -1.0), np.zeros(300), np.full(300, 1.0)])

    res = adaptive_conformal_calibrate(q_val, y_val, q_test, y_test, alpha=0.20, gamma=0.05, horizon=5, window=120)
    assert res.raw_coverage_pct < 55.0
    assert 70.0 <= res.cal_coverage_pct <= 90.0
    assert np.all(res.calibrated_quantiles[:, 0] <= res.calibrated_quantiles[:, 1])
    assert np.all(res.calibrated_quantiles[:, 1] <= res.calibrated_quantiles[:, 2])

    # Causality check: changing future y_test[t0:] must NOT alter margins[:t0 + horizon]
    y_mut = y_test.copy()
    y_mut[100:] = 999.0
    res_mut = adaptive_conformal_calibrate(q_val, y_val, q_test, y_mut, alpha=0.20, gamma=0.05, horizon=5, window=120)
    np.testing.assert_array_equal(res.margins[:105], res_mut.margins[:105])

    assert fit_conformal_margin(q_val, y_val, alpha=0.20) > 1.0


def test_learnable_modwpt_is_strictly_causal_and_regularized() -> None:
    torch.manual_seed(0)
    layer = LearnableCausalMODWPT(wavelet="db2", level=3, reg_weight=0.05)
    # At init from exact orthogonal db2, orthogonality loss should be near 0
    assert float(layer.orthogonality_loss().item()) < 1e-6

    x = torch.randn(3, 64, 5)
    x_mut = x.clone()
    x_mut[:, 40:, :] += 100.0
    y1 = layer(x)
    y2 = layer(x_mut)
    assert y1.shape == (3, 64, 5, 8)
    max_diff = float((y1[:, :40, :, :] - y2[:, :40, :, :]).abs().max().item())
    assert max_diff == 0.0, f"LearnableCausalMODWPT leaked future data: diff={max_diff}"

    # Verify gradient flows through learnable filter parameters
    loss = y1.mean() + layer.orthogonality_loss()
    loss.backward()
    assert layer.h.grad is not None and float(layer.h.grad.abs().sum()) > 0.0
    assert layer.g.grad is not None and float(layer.g.grad.abs().sum()) > 0.0


def test_wpd_patch_transformer_with_learnable_wavelet_and_cross_sectional_attn() -> None:
    cfg = ModelConfig(
        seq_length=32,
        patch_len=8,
        patch_stride=4,
        d_model=32,
        nhead=4,
        num_layers=1,
        use_learnable_wavelet=True,
        use_cross_sectional_attn=True,
    )
    model = WPDPatchTransformer(6, 8, 4, 3, cfg, n_tickers=6, n_sectors=3, wavelet="db2", wavelet_level=3)
    xb = torch.randn(6, 32, 6, 8)
    xc = torch.randn(6, 32, 4)
    tid = torch.arange(6)
    sid = torch.arange(6) % 3
    out = model(xb, xc, ticker_id=tid, sector_id=sid, cross_sectional=True)
    assert out["mean"].shape == (6, 3)
    assert model.wavelet_reg_loss() is not None


def test_cpcv_splits_and_pbo() -> None:
    dates = pd.bdate_range("2020-01-01", periods=600)
    splits = make_cpcv_splits(dates, n_groups=6, n_test_groups=2, purge_days=5, embargo_days=5)
    assert len(splits) == 15  # C(6, 2)
    for s in splits:
        assert len(set(s.train_dates) & set(s.test_dates)) == 0
        assert len(set(s.val_dates) & set(s.test_dates)) == 0

    # PBO over 10 noisy strategies should be finite and within [0, 1]
    rng = np.random.default_rng(7)
    rets_mat = rng.normal(0.0, 0.01, size=(400, 10))
    pbo_res = compute_pbo_cscv(rets_mat, n_partitions=8)
    assert 0.0 <= pbo_res["PBO"] <= 1.0
    assert pbo_res["N_Strategies"] == 10


def test_hysteresis_and_mvo_turnover_optimizer() -> None:
    tickers = np.array([f"S{i}" for i in range(10)])
    preds = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    # Incumbent long S7 stays inside top-40% exit buffer even though S8/S9 rank higher
    prev = {"S9": 0.25, "S7": 0.25, "S0": -0.25, "S2": -0.25}
    w_hys = compute_hysteresis_weights(tickers, preds, prev, enter_frac=0.2, exit_frac=0.4)
    assert abs(sum(w_hys.values())) < 1e-10
    assert "S7" in w_hys and w_hys["S7"] > 0

    rng = np.random.default_rng(1)
    hist = rng.normal(0.0, 0.015, size=(90, 10))
    w_mvo = optimize_turnover_aware_weights(tickers, preds, prev, hist, risk_aversion=10.0, turnover_penalty=0.002)
    assert abs(sum(w_mvo.values())) < 1e-6
    assert sum(abs(v) for v in w_mvo.values()) <= 1.0 + 1e-5


def test_factor_attribution_and_regime_breakdown() -> None:
    ohlcv, macro = make_synthetic_market_data(["MSFT"], n_days=400, seed=11)
    dates = macro.index[1:]
    rf = extract_daily_rf_series(macro, dates)
    assert float(rf.mean()) > 0.0
    factors = build_proxy_factors(macro, dates, rf_daily=rf)
    # Create strategy with true beta=1.2 to MKT_RF + positive alpha
    sr = 0.001 + 1.2 * factors["MKT_RF"] + rf
    attr = run_factor_attribution(sr, factors, rf_daily=rf)
    assert abs(attr["Betas"]["MKT_RF"] - 1.2) < 0.05
    assert attr["Ann_Alpha"] > 0.20
    assert attr["Factor_R2"] > 0.99

    reg = compute_regime_breakdown(sr, macro, rf_daily=rf)
    assert "Bull_Mkt_63d" in reg and "High_VIX" in reg


def test_cross_sectional_shrunk_ensemble_blending() -> None:
    rng = np.random.default_rng(3)
    dates = np.repeat(np.arange(40), 10)
    y = rng.normal(size=400)
    preds = {
        "Good": (y * 0.6 + rng.normal(0.0, 0.5, 400), y * 0.5),
        "Bad": (-y * 0.5, -y * 0.5),
    }
    blended, w = blend_predictions_val_weighted(preds, y, val_dates=dates, mode="cross_sectional", shrinkage=0.2)
    assert w["Good"] > w["Bad"]
    assert w["Bad"] > 0.0  # shrinkage prevents zeroing out completely
    assert abs(sum(w.values()) - 1.0) < 1e-10
    assert np.isfinite(blended).all()


def test_sector_etf_and_earnings_features_causal() -> None:
    ohlcv_map, macro_df = make_synthetic_market_data(["MSFT", "XLK"], n_days=300, seed=5)
    ed = pd.DatetimeIndex(["2019-04-20", "2019-07-20", "2019-10-20"])
    f_cfg = FeatureConfig(horizons=[1, 5], primary_horizon=5, target_type="sector_excess_vol_norm")
    w_cfg = WaveletConfig(wavelet="db2", level=2)
    b = compute_asset_features(
        "MSFT",
        ohlcv_map["MSFT"],
        macro_df,
        f_cfg,
        w_cfg,
        sector="Technology",
        sector_etf_close=ohlcv_map["XLK"]["Close"],
        earnings_dates=ed,
    )
    assert b is not None
    assert "stock_minus_sector_5d" in b.context_feature_names
    assert "days_since_earnings_norm" in b.context_feature_names
    assert "earnings_post_5d" in b.context_feature_names

    # Statistical baselines smoke check
    y_ser = pd.Series(b.y_model[:, 1], index=b.dates)
    ar = fit_predict_ar1(y_ser.iloc[:100], b.dates[100:130], horizon=5)
    assert len(ar.test_pred) == 30
    mom = predict_momentum_signal(b.raw_df.iloc[:50], b.raw_df.iloc[50:80])
    assert mom is not None and len(mom.test_pred) == 30


def test_predict_live_smoke(tmp_path: Path) -> None:
    cfg = Config()
    cfg.output_dir = str(tmp_path / "out")
    cfg.wavelet.level = 2
    cfg.features.horizons = [1, 5]
    cfg.features.primary_horizon = 5
    cfg.model.seq_length = 24
    cfg.model.patch_len = 6
    cfg.model.patch_stride = 3
    cfg.model.d_model = 24
    cfg.model.num_layers = 1
    cfg.training.epochs = 2
    cfg.training.seeds = [42]
    log_csv = tmp_path / "paper_trades.csv"
    df = run_predict_live(cfg, ["MSFT", "AAPL"], synthetic=True, log_file=log_csv)
    assert len(df) == 2
    assert log_csv.exists()
    assert {"q10_aci", "q50", "q90_aci", "prob_up", "suggested_pos"}.issubset(df.columns)
    assert np.all(df["q10_aci"] <= df["q50"])
    assert np.all(df["q50"] <= df["q90_aci"])
