"""End-to-end offline smoke tests for single-asset and pooled multi-asset panel pipelines."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from wpd_transformer.config import Config
from wpd_transformer.pipeline import run_panel, run_single


def _fast_cfg(tmp_path: Path) -> Config:
    cfg = Config()
    cfg.output_dir = str(tmp_path / "outputs")
    cfg.wavelet.wavelet = "db2"
    cfg.wavelet.level = 2
    cfg.features.horizons = [1, 5]
    cfg.features.primary_horizon = 5
    cfg.model.seq_length = 24
    cfg.model.patch_len = 6
    cfg.model.patch_stride = 3
    cfg.model.d_model = 24
    cfg.model.nhead = 4
    cfg.model.num_layers = 1
    cfg.training.epochs = 3
    cfg.training.batch_size = 64
    cfg.training.patience = 3
    cfg.training.seeds = [42]
    cfg.cv.n_splits = 2
    cfg.cv.min_train_days = 400
    cfg.cv.test_days = 100
    cfg.cv.embargo_days = 5
    cfg.backtest.rebalance_every = 5
    return cfg


def test_single_pipeline_smoke(tmp_path: Path) -> None:
    cfg = _fast_cfg(tmp_path)
    summary_df, results = run_single(
        cfg,
        ticker="TEST",
        synthetic=True,
        run_name="smoke_single",
        include_baselines=True,
        include_ablations=True,
    )
    assert len(results) >= 4
    assert "WPD-PatchTransformer" in summary_df["Model"].values
    assert "VanillaTransformer" in summary_df["Model"].values
    assert "Ridge" in summary_df["Model"].values
    assert np.all(np.isfinite(summary_df["Sharpe(Net)"].to_numpy()))

    out_dir = tmp_path / "outputs" / "smoke_single"
    for fname in [
        "summary_metrics.csv",
        "oos_predictions.csv",
        "metrics.json",
        "config_used.yaml",
        "equity_drawdown.png",
        "model_comparison.png",
        "quantile_forecast.png",
        "wavelet_decomposition.png",
    ]:
        assert (out_dir / fname).exists(), f"Missing expected artifact: {fname}"


def test_panel_pipeline_smoke(tmp_path: Path) -> None:
    cfg = _fast_cfg(tmp_path)
    tickers = ["AAA", "BBB", "CCC", "DDD", "EEE", "FFF"]
    summary_df, results = run_panel(
        cfg,
        tickers=tickers,
        synthetic=True,
        run_name="smoke_panel",
        include_baselines=True,
        include_ablations=False,
    )
    assert len(results) >= 3
    assert "WPD-PatchTransformer" in summary_df["Model"].values
    assert "Ensemble" in summary_df["Model"].values
    assert np.all(np.isfinite(summary_df["Sharpe(Net)"].to_numpy()))

    out_dir = tmp_path / "outputs" / "smoke_panel"
    for fname in ["summary_metrics.csv", "oos_predictions.csv", "metrics.json", "equity_drawdown.png"]:
        assert (out_dir / fname).exists(), f"Missing expected artifact: {fname}"
