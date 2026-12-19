"""Strict zero-lookahead causality verification tests (perturbation proofs)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from wpd_transformer.config import CVConfig, FeatureConfig, WaveletConfig
from wpd_transformer.data import make_synthetic_market_data
from wpd_transformer.dataset import build_fold_data, make_walk_forward_splits
from wpd_transformer.features import compute_asset_features
from wpd_transformer.wavelets import (
    legacy_noncausal_wpd_2d,
    verify_causality,
)


@pytest.mark.parametrize("wavelet", ["haar", "db2", "db3", "db4", "sym4"])
@pytest.mark.parametrize("level", [1, 2, 3])
def test_modwpt_is_strictly_causal(wavelet: str, level: int) -> None:
    diff = verify_causality(wavelet=wavelet, level=level, method="modwpt", n_samples=260, cut_index=150)
    assert diff == 0.0, f"MODWPT ({wavelet}, level={level}) leaked future information! diff={diff}"


def test_rolling_wpd_is_strictly_causal() -> None:
    diff = verify_causality(wavelet="db2", level=2, method="rolling_wpd", rolling_window=64, n_samples=160, cut_index=120)
    assert diff == 0.0, f"Rolling WPD leaked future information! diff={diff}"


def test_legacy_symmetric_wpd_actually_leaks_future() -> None:
    """Confirms the bug in v1: symmetric full-split WPD leaks future observations backward."""
    rng = np.random.default_rng(7)
    x = rng.normal(0.0, 1.0, size=(200, 1))
    x_mut = x.copy()
    x_mut[121:] += 50.0
    x.setflags(write=False)  # mirrors read-only pandas Copy-on-Write views
    y1 = legacy_noncausal_wpd_2d(x, wavelet="db3", level=2)
    y2 = legacy_noncausal_wpd_2d(x_mut, wavelet="db3", level=2)
    leak = float(np.max(np.abs(y1[:121] - y2[:121])))
    assert leak > 1.0, f"Expected legacy symmetric WPD to leak future data, got leak={leak}"


def test_feature_pipeline_is_strictly_causal() -> None:
    ohlcv_map, macro_df = make_synthetic_market_data(["AAPL"], n_days=400, seed=123)
    ohlcv = ohlcv_map["AAPL"].copy()
    cut_pos = 300
    cut_date = ohlcv.index[cut_pos]

    # Mutate ALL future OHLCV and macro values strictly after cut_date
    ohlcv_mut = ohlcv.copy()
    ohlcv_mut.iloc[cut_pos + 1 :] *= 3.5
    macro_mut = macro_df.copy()
    macro_mut.iloc[cut_pos + 1 :] *= 2.5

    f_cfg = FeatureConfig(horizons=[1, 5], primary_horizon=5)
    w_cfg = WaveletConfig(enabled=True, wavelet="db2", level=3, method="modwpt")

    b1 = compute_asset_features("AAPL", ohlcv, macro_df, f_cfg, w_cfg, include_targets=False)
    b2 = compute_asset_features("AAPL", ohlcv_mut, macro_mut, f_cfg, w_cfg, include_targets=False)
    assert b1 is not None and b2 is not None

    m1 = b1.dates <= cut_date
    m2 = b2.dates <= cut_date
    assert np.array_equal(b1.dates[m1], b2.dates[m2])
    np.testing.assert_allclose(b1.X_bands[m1], b2.X_bands[m2], rtol=0.0, atol=0.0)
    np.testing.assert_allclose(b1.X_context[m1], b2.X_context[m2], rtol=0.0, atol=0.0)
    np.testing.assert_allclose(b1.daily_vol[m1], b2.daily_vol[m2], rtol=0.0, atol=0.0)
    np.testing.assert_allclose(
        b1.raw_df.loc[b1.dates[m1]].to_numpy(),
        b2.raw_df.loc[b2.dates[m2]].to_numpy(),
        rtol=0.0,
        atol=0.0,
    )


def test_target_alignment_zero_gap_bug() -> None:
    ohlcv_map, macro_df = make_synthetic_market_data(["MSFT"], n_days=400, seed=99)
    ohlcv = ohlcv_map["MSFT"]
    f_cfg = FeatureConfig(horizons=[1, 5, 20], primary_horizon=5, target_type="raw")
    w_cfg = WaveletConfig(enabled=True, wavelet="db2", level=2, method="modwpt")
    bundle = compute_asset_features("MSFT", ohlcv, macro_df, f_cfg, w_cfg, include_targets=True)
    assert bundle is not None

    close = ohlcv["Close"]
    # Verify exact alignment on 10 sample dates
    for i in range(0, min(50, len(bundle.dates)), 5):
        dt = bundle.dates[i]
        pos = ohlcv.index.get_loc(dt)
        expected_next = float(close.iloc[pos + 1] / close.iloc[pos] - 1.0)
        np.testing.assert_allclose(bundle.next_day_ret[i], expected_next, rtol=1e-5, atol=1e-6)
        for h_idx, h in enumerate(f_cfg.horizons):
            expected_log = float(np.log(close.iloc[pos + h] / close.iloc[pos]))
            np.testing.assert_allclose(bundle.y_log_ret[i, h_idx], expected_log, rtol=1e-5, atol=1e-6)
            np.testing.assert_allclose(bundle.y_raw_ret[i, h_idx], np.expm1(expected_log), rtol=1e-5, atol=1e-6)


def test_scaler_fits_only_on_train_split() -> None:
    ohlcv_map, macro_df = make_synthetic_market_data(["MSFT"], n_days=500, seed=7)
    f_cfg = FeatureConfig(horizons=[1, 5], primary_horizon=5)
    w_cfg = WaveletConfig(enabled=True, wavelet="db2", level=2, method="modwpt")
    b1 = compute_asset_features("MSFT", ohlcv_map["MSFT"], macro_df, f_cfg, w_cfg)
    assert b1 is not None

    cv_cfg = CVConfig(n_splits=1, min_train_days=200, val_ratio=0.2, test_days=80, embargo_days=5)
    splits = make_walk_forward_splits(b1.dates, cv_cfg, max_horizon=5)
    fd1 = build_fold_data({"MSFT": b1}, splits[0], seq_length=32, primary_horizon_idx=1)

    # Corrupt test features massively; scaler center/scale fit on train MUST stay identical
    b2_xb = b1.X_bands.copy()
    test_mask = b1.dates.isin(set(splits[0].test_dates))
    b2_xb[test_mask] = b2_xb[test_mask] * 100.0 + 500.0
    from dataclasses import replace

    b2 = replace(b1, X_bands=b2_xb)
    fd2 = build_fold_data({"MSFT": b2}, splits[0], seq_length=32, primary_horizon_idx=1)

    np.testing.assert_array_equal(fd1.bands_scaler.center_, fd2.bands_scaler.center_)
    np.testing.assert_array_equal(fd1.bands_scaler.scale_, fd2.bands_scaler.scale_)
    np.testing.assert_array_equal(fd1.ctx_scaler.center_, fd2.ctx_scaler.center_)
    np.testing.assert_array_equal(fd1.ctx_scaler.scale_, fd2.ctx_scaler.scale_)
