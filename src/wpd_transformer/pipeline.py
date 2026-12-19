"""End-to-end v3.0 walk-forward forecasting, calibration, attribution, tuning & live inference."""

from __future__ import annotations

import copy
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from wpd_transformer.attribution import (
    build_proxy_factors,
    compute_regime_breakdown,
    run_factor_attribution,
)
from wpd_transformer.backtest import (
    BacktestResult,
    backtest_cross_sectional,
    backtest_single_asset,
    print_comparison_table,
)
from wpd_transformer.conformal import adaptive_conformal_calibrate, fit_conformal_margin
from wpd_transformer.config import Config, WaveletConfig
from wpd_transformer.cpcv import compute_pbo_cscv
from wpd_transformer.data import (
    extract_daily_rf_series,
    fetch_earnings_dates_optional,
    fetch_macro_proxies,
    fetch_ohlcv_batch,
    fetch_sec_fundamentals_optional,
    fetch_sector_etfs,
    load_pit_universe,
    make_synthetic_market_data,
)
from wpd_transformer.dataset import build_fold_data, make_walk_forward_splits
from wpd_transformer.features import (
    AssetFeatureBundle,
    apply_cross_sectional_zscore,
    compute_asset_features,
)
from wpd_transformer.models import VanillaTransformerBaseline, WPDPatchTransformer
from wpd_transformer.models.baselines import (
    blend_predictions_val_weighted,
    fit_predict_lightgbm,
    fit_predict_ridge,
    fit_predict_xgboost,
)
from wpd_transformer.models.foundation import (
    fit_predict_ar1,
    predict_momentum_signal,
    try_predict_chronos_zeroshot,
)
from wpd_transformer.tracking import log_experiment
from wpd_transformer.train import get_device, predict_dataset, train_and_predict_ensemble, train_single_model
from wpd_transformer.visualization import (
    plot_equity_and_drawdown,
    plot_model_comparison,
    plot_quantile_forecast,
    plot_wavelet_decomposition,
)

logger = logging.getLogger(__name__)


def _prepare_bundles(
    ohlcv_map: Dict[str, pd.DataFrame],
    macro_df: pd.DataFrame,
    sector_map: Dict[str, str],
    cfg: Config,
    sector_etfs: Optional[Dict[str, pd.Series]] = None,
    wavelet_cfg_override: Optional[WaveletConfig] = None,
    cross_sectional: bool = False,
    include_targets: bool = True,
) -> Dict[str, AssetFeatureBundle]:
    w_cfg = wavelet_cfg_override or cfg.wavelet
    sec_etfs = sector_etfs or {}
    bundles: Dict[str, AssetFeatureBundle] = {}
    for ticker, df in ohlcv_map.items():
        sec = sector_map.get(ticker, "Unknown")
        ed = fetch_earnings_dates_optional(ticker) if cfg.data.use_earnings_events else None
        sec_fund = fetch_sec_fundamentals_optional(ticker) if cfg.data.use_sec_fundamentals else None
        b = compute_asset_features(
            ticker=ticker,
            ohlcv=df,
            macro_df=macro_df,
            feature_cfg=cfg.features,
            wavelet_cfg=w_cfg,
            sector=sec,
            include_targets=include_targets,
            sector_etf_close=sec_etfs.get(sec),
            earnings_dates=ed,
            sec_fundamentals=sec_fund,
        )
        if b is not None:
            bundles[ticker] = b
    if not bundles:
        raise ValueError("No tickers had sufficient valid history after causal feature engineering.")
    if cross_sectional and cfg.features.cross_sectional_zscore and len(bundles) >= 3:
        bundles = apply_cross_sectional_zscore(bundles, clip=cfg.features.clip_zscore)
    return bundles


def _multi_horizon_blend(mean_preds: np.ndarray, val_mean: np.ndarray) -> np.ndarray:
    """Blend multi-horizon heads [h1, h5, h20] scaled by validation std for balanced variance."""
    stds = np.std(val_mean, axis=0)
    stds = np.where(stds > 1e-6, stds, 1.0)
    norm_test = mean_preds / stds[None, :]
    return np.mean(norm_test, axis=1)


def _apply_pit_filter(meta: pd.DataFrame, pit_df: Optional[pd.DataFrame]) -> pd.DataFrame:
    """Filter panel rows to point-in-time historical constituents when CSV supplied."""
    if pit_df is None or pit_df.empty:
        return meta
    in_u = pit_df[pit_df["InUniverse"]][["Date", "Ticker"]].copy()
    return meta.merge(in_u, on=["Date", "Ticker"], how="inner")


def _save_run_artifacts(
    out_dir: Path,
    summary_df: pd.DataFrame,
    oos_df: pd.DataFrame,
    results: List[BacktestResult],
    cfg: Config,
    run_name: str,
    mode: str,
    extra: Optional[Dict[str, object]] = None,
    title: str = "Walk-Forward Out-of-Sample Results",
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(out_dir / "summary_metrics.csv", index=False)
    oos_df.to_csv(out_dir / "oos_predictions.csv", index=False)
    cfg.save_yaml(out_dir / "config_used.yaml")

    metrics_payload: Dict[str, object] = {res.name: res.metrics for res in results}
    if extra:
        metrics_payload["_meta"] = extra
    with (out_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2, default=float)

    plot_equity_and_drawdown(results, out_dir / "equity_drawdown.png", title=title)
    plot_model_comparison(summary_df, out_dir / "model_comparison.png", title=title)

    log_experiment(
        output_dir=cfg.output_dir,
        run_name=run_name,
        mode=mode,
        cfg_dict=cfg.to_dict(),
        metrics={res.name: res.metrics for res in results},
        use_mlflow=cfg.backtest.use_mlflow,
    )


def _compute_pbo_summary(results: List[BacktestResult]) -> Optional[Dict[str, object]]:
    """Compute CSCV Probability of Backtest Overfitting across evaluated model strategies."""
    cand = [r for r in results if not r.name.startswith("VolTarget-") and not r.equity_df.empty]
    if len(cand) < 2:
        return None
    aligned = pd.concat([r.equity_df["Strategy_Return"].rename(r.name) for r in cand], axis=1).dropna()
    if len(aligned) < 60:
        return None
    try:
        return compute_pbo_cscv(aligned.to_numpy(dtype=np.float64), n_partitions=8)
    except Exception as exc:
        logger.warning("PBO computation skipped: %s", exc)
        return None


def _make_model_factory(fold_data, n_horizons: int, cfg: Config):
    return lambda: WPDPatchTransformer(
        n_wave_channels=fold_data.n_wave_channels,
        n_bands=fold_data.n_bands,
        n_ctx_channels=fold_data.n_ctx_channels,
        n_horizons=n_horizons,
        cfg=cfg.model,
        n_tickers=len(fold_data.ticker_to_id),
        n_sectors=len(fold_data.sector_to_id),
        wavelet=cfg.wavelet.wavelet,
        wavelet_level=cfg.wavelet.level,
        learnable_reg_weight=cfg.wavelet.learnable_reg_weight,
    )


def run_single(
    cfg: Config,
    ticker: Optional[str] = None,
    synthetic: bool = False,
    run_name: Optional[str] = None,
    include_baselines: bool = True,
    include_ablations: bool = True,
    include_foundation: bool = False,
    force_refresh: bool = False,
) -> Tuple[pd.DataFrame, List[BacktestResult]]:
    """Run purged walk-forward CV on a single stock with ACI calibration, Rf, attribution & PBO."""
    ticker = (ticker or cfg.data.default_ticker).upper()
    device = get_device()
    logger.info("Running SINGLE-ASSET v3 walk-forward pipeline for %s on device=%s", ticker, device)

    # Infer sector for sector-ETF matching
    sector_map = {t: sec for sec, tlist in cfg.data.panel_tickers.items() for t in tlist}
    ticker_sector = sector_map.get(ticker, "Single")

    if synthetic:
        ohlcv_map, macro_df = make_synthetic_market_data([ticker], n_days=1500, seed=42)
        sector_etfs: Dict[str, pd.Series] = {}
    else:
        ohlcv_map = fetch_ohlcv_batch([ticker], cfg.data, force_refresh=force_refresh)
        if ticker not in ohlcv_map:
            raise ValueError(f"Could not fetch OHLCV data for {ticker}.")
        ref_idx = ohlcv_map[ticker].index
        macro_df = fetch_macro_proxies(cfg.data, reference_index=ref_idx, force_refresh=force_refresh)
        sector_etfs = fetch_sector_etfs(cfg.data, reference_index=ref_idx, force_refresh=force_refresh)

    bundles = _prepare_bundles(
        ohlcv_map, macro_df, {ticker: ticker_sector}, cfg, sector_etfs=sector_etfs, cross_sectional=False
    )
    bundle = bundles[ticker]
    all_dates = bundle.dates
    max_h = max(cfg.features.horizons)
    primary_idx = cfg.features.primary_horizon_idx
    splits = make_walk_forward_splits(all_dates, cfg.cv, max_horizon=max_h)
    logger.info("Prepared %d purged walk-forward folds (%d usable trading days).", len(splits), len(all_dates))

    bundles_nowpd: Optional[Dict[str, AssetFeatureBundle]] = None
    if include_ablations and cfg.wavelet.enabled:
        nw_cfg = copy.deepcopy(cfg.wavelet)
        nw_cfg.enabled = False
        bundles_nowpd = _prepare_bundles(
            ohlcv_map, macro_df, {ticker: ticker_sector}, cfg, sector_etfs=sector_etfs, wavelet_cfg_override=nw_cfg
        )

    oos_chunks: List[pd.DataFrame] = []
    q_raw_chunks: List[np.ndarray] = []
    q_cal_chunks: List[np.ndarray] = []
    val_scales: Dict[str, List[float]] = {}

    for split in splits:
        logger.info(
            "Fold %d/%d: train=%d, val=%d, test=%d (purge=%d, embargo=%d)",
            split.fold + 1, len(splits), len(split.train_dates), len(split.val_dates),
            len(split.test_dates), split.purge_days, split.embargo_days,
        )
        fold_data = build_fold_data(
            bundles, split, seq_length=cfg.model.seq_length, primary_horizon_idx=primary_idx
        )
        meta = fold_data.test_meta_df.copy()
        meta["Fold"] = split.fold
        n_horizons = len(cfg.features.horizons)
        quantiles = tuple(cfg.model.quantiles)
        model_vt: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}

        # 1. Flagship WPD-PatchTransformer
        val_b, test_b, _ = train_and_predict_ensemble(
            model_factory=_make_model_factory(fold_data, n_horizons, cfg),
            train_ds=fold_data.train_ds,
            val_ds=fold_data.val_ds,
            test_ds=fold_data.test_ds,
            cfg=cfg.training,
            n_horizons=n_horizons,
            primary_horizon_idx=primary_idx,
            quantiles=quantiles,
            device=device,
            label="WPD-PatchTransformer",
        )
        vp = val_b.mean[:, primary_idx]
        tp = test_b.mean[:, primary_idx]
        meta["pred_WPD_PatchTST"] = tp
        meta["dir_prob_WPD_PatchTST"] = test_b.dir_prob[:, primary_idx]
        model_vt["WPD-PatchTransformer"] = (vp, tp)
        val_scales.setdefault("WPD-PatchTransformer", []).append(max(float(np.std(vp)), 1e-6))

        # Multi-horizon blended head [1d, 5d, 20d]
        if cfg.backtest.use_multi_horizon_blend and n_horizons > 1:
            vp_mh = _multi_horizon_blend(val_b.mean, val_b.mean)
            tp_mh = _multi_horizon_blend(test_b.mean, val_b.mean)
            meta["pred_WPD_MultiHorizon"] = tp_mh
            val_scales.setdefault("WPD-MultiHorizon", []).append(max(float(np.std(vp_mh)), 1e-6))

        # Strictly causal Adaptive Conformal Inference (ACI-CQR) calibration
        qv_raw = val_b.quantiles[:, primary_idx, :]
        qt_raw = test_b.quantiles[:, primary_idx, :]
        aci = adaptive_conformal_calibrate(
            q_val=qv_raw,
            y_val=fold_data.y_tab_val,
            q_test=qt_raw,
            y_test=fold_data.y_tab_test,
            alpha=cfg.backtest.conformal_alpha,
            gamma=cfg.backtest.conformal_gamma,
            horizon=cfg.features.primary_horizon,
            window=cfg.backtest.conformal_window,
        )
        q_raw_chunks.append(qt_raw)
        q_cal_chunks.append(aci.calibrated_quantiles)
        meta["q10_cal"] = aci.calibrated_quantiles[:, 0]
        meta["q50_cal"] = aci.calibrated_quantiles[:, 1]
        meta["q90_cal"] = aci.calibrated_quantiles[:, 2]

        # 2. Ablations
        if include_ablations:
            vb_v, tb_v, _ = train_and_predict_ensemble(
                model_factory=lambda: VanillaTransformerBaseline(
                    n_wave_channels=fold_data.n_wave_channels,
                    n_bands=fold_data.n_bands,
                    n_ctx_channels=fold_data.n_ctx_channels,
                    n_horizons=n_horizons,
                    cfg=cfg.model,
                ),
                train_ds=fold_data.train_ds,
                val_ds=fold_data.val_ds,
                test_ds=fold_data.test_ds,
                cfg=cfg.training,
                n_horizons=n_horizons,
                primary_horizon_idx=primary_idx,
                quantiles=quantiles,
                device=device,
                label="VanillaTransformer",
            )
            meta["pred_VanillaTransformer"] = tb_v.mean[:, primary_idx]
            val_scales.setdefault("VanillaTransformer", []).append(max(float(np.std(vb_v.mean[:, primary_idx])), 1e-6))

            if bundles_nowpd is not None:
                fd_nw = build_fold_data(
                    bundles_nowpd, split, seq_length=cfg.model.seq_length, primary_horizon_idx=primary_idx
                )
                nw_cfg_m = copy.deepcopy(cfg.model)
                nw_cfg_m.use_learnable_wavelet = False
                vb_nw, tb_nw, _ = train_and_predict_ensemble(
                    model_factory=lambda: WPDPatchTransformer(
                        n_wave_channels=fd_nw.n_wave_channels,
                        n_bands=fd_nw.n_bands,
                        n_ctx_channels=fd_nw.n_ctx_channels,
                        n_horizons=n_horizons,
                        cfg=nw_cfg_m,
                        n_tickers=len(fd_nw.ticker_to_id),
                        n_sectors=len(fd_nw.sector_to_id),
                    ),
                    train_ds=fd_nw.train_ds,
                    val_ds=fd_nw.val_ds,
                    test_ds=fd_nw.test_ds,
                    cfg=cfg.training,
                    n_horizons=n_horizons,
                    primary_horizon_idx=primary_idx,
                    quantiles=quantiles,
                    device=device,
                    label="PatchTST-NoWPD",
                )
                nw_map_t = dict(zip(fd_nw.test_meta_df["Date"], tb_nw.mean[:, primary_idx]))
                nw_map_v = dict(zip(fd_nw.val_meta_df["Date"], vb_nw.mean[:, primary_idx]))
                meta["pred_PatchTST_NoWPD"] = np.array([nw_map_t.get(d, 0.0) for d in meta["Date"]], dtype=np.float64)
                vp_nw = np.array([nw_map_v.get(d, 0.0) for d in fold_data.val_meta_df["Date"]], dtype=np.float64)
                val_scales.setdefault("PatchTST-NoWPD", []).append(max(float(np.std(vp_nw)), 1e-6))

        # 3. Strong tabular & statistical baselines
        if include_baselines:
            r_pred = fit_predict_ridge(
                fold_data.X_tab_train, fold_data.y_tab_train, fold_data.X_tab_val, fold_data.X_tab_test
            )
            meta["pred_Ridge"] = r_pred.test_pred
            model_vt["Ridge"] = (r_pred.val_pred, r_pred.test_pred)
            val_scales.setdefault("Ridge", []).append(max(float(np.std(r_pred.val_pred)), 1e-6))

            l_pred = fit_predict_lightgbm(
                fold_data.X_tab_train, fold_data.y_tab_train, fold_data.X_tab_val, fold_data.y_tab_val, fold_data.X_tab_test
            )
            if l_pred is not None:
                meta["pred_LightGBM"] = l_pred.test_pred
                model_vt["LightGBM"] = (l_pred.val_pred, l_pred.test_pred)
                val_scales.setdefault("LightGBM", []).append(max(float(np.std(l_pred.val_pred)), 1e-6))

            x_pred = fit_predict_xgboost(
                fold_data.X_tab_train, fold_data.y_tab_train, fold_data.X_tab_val, fold_data.y_tab_val, fold_data.X_tab_test
            )
            if x_pred is not None:
                meta["pred_XGBoost"] = x_pred.test_pred
                model_vt["XGBoost"] = (x_pred.val_pred, x_pred.test_pred)
                val_scales.setdefault("XGBoost", []).append(max(float(np.std(x_pred.val_pred)), 1e-6))

            # Statistical baselines: AR(1) and Vol-Scaled 20d Momentum
            tr_y_ser = pd.Series(
                bundle.y_model[:, primary_idx], index=bundle.dates
            ).reindex(split.train_dates)
            ar_pred = fit_predict_ar1(tr_y_ser, pd.DatetimeIndex(meta["Date"]), horizon=cfg.features.primary_horizon, val_dates=pd.DatetimeIndex(fold_data.val_meta_df["Date"]))
            meta["pred_AR1"] = ar_pred.test_pred
            val_scales.setdefault("AR1", []).append(max(float(np.std(ar_pred.val_pred)), 1e-6))

            mom_pred = predict_momentum_signal(
                bundle.raw_df.reindex(fold_data.val_meta_df["Date"]).fillna(0.0),
                bundle.raw_df.reindex(meta["Date"]).fillna(0.0),
            )
            if mom_pred is not None:
                meta["pred_TS_Momentum20d"] = mom_pred.test_pred
                val_scales.setdefault("TS-Momentum20d", []).append(max(float(np.std(mom_pred.val_pred)), 1e-6))

        # 4. Shrunk validation-IC Ensemble
        if len(model_vt) > 1:
            blend_test, weights = blend_predictions_val_weighted(
                model_vt, fold_data.y_tab_val, shrinkage=cfg.backtest.ensemble_shrinkage
            )
            meta["pred_Ensemble"] = blend_test
            val_scales.setdefault("Ensemble", []).append(1.0)
            logger.info("  Fold %d Ensemble weights: %s", split.fold, {k: round(v, 3) for k, v in weights.items()})

        oos_chunks.append(meta)

    oos_df = pd.concat(oos_chunks, axis=0, ignore_index=True).sort_values("Date").reset_index(drop=True)
    all_q_raw = np.concatenate(q_raw_chunks, axis=0)
    all_q_cal = np.concatenate(q_cal_chunks, axis=0)
    dates_oos = pd.DatetimeIndex(oos_df["Date"])
    nxt_rets = oos_df["next_day_ret"].to_numpy(dtype=np.float64)
    dvol = oos_df["daily_vol"].to_numpy(dtype=np.float64)
    y_true_h = oos_df["y_model"].to_numpy(dtype=np.float64)
    h_lag = cfg.features.primary_horizon

    # Causal dynamic risk-free rate from ^IRX
    rf_series = (
        extract_daily_rf_series(macro_df, dates_oos)
        if cfg.backtest.use_dynamic_rf
        else pd.Series(0.0, index=dates_oos)
    )
    rf_arr = rf_series.to_numpy(dtype=np.float64)

    # Optional Chronos zero-shot foundation model benchmark
    if include_foundation and not synthetic:
        chronos_out = try_predict_chronos_zeroshot(
            ohlcv_map[ticker]["Close"], dates_oos, horizon=h_lag, context_len=cfg.model.seq_length
        )
        if chronos_out is not None:
            c_map = dict(zip(pd.DatetimeIndex(chronos_out["dates"]), chronos_out["pred"]))
            oos_df["pred_Chronos"] = [c_map.get(d, np.nan) for d in dates_oos]

    model_cols = [
        ("WPD-PatchTransformer", "pred_WPD_PatchTST", all_q_cal),
        ("WPD-MultiHorizon", "pred_WPD_MultiHorizon", None),
        ("Ensemble", "pred_Ensemble", None),
        ("PatchTST-NoWPD", "pred_PatchTST_NoWPD", None),
        ("VanillaTransformer", "pred_VanillaTransformer", None),
        ("LightGBM", "pred_LightGBM", None),
        ("XGBoost", "pred_XGBoost", None),
        ("Ridge", "pred_Ridge", None),
        ("TS-Momentum20d", "pred_TS_Momentum20d", None),
        ("AR1", "pred_AR1", None),
    ]
    active_models = [(n, c, q) for n, c, q in model_cols if c in oos_df.columns]
    n_trials = max(2, len(active_models))

    results: List[BacktestResult] = []
    for name, col, q_arr in active_models:
        scale = float(np.median(val_scales[name])) if name in val_scales else None
        res = backtest_single_asset(
            dates=dates_oos,
            predictions=oos_df[col].to_numpy(dtype=np.float64),
            next_day_returns=nxt_rets,
            daily_vol=dvol,
            cfg=cfg.backtest,
            name=name,
            y_true_horizon=y_true_h,
            y_quantiles=q_arr,
            signal_scale=scale,
            horizon_lag=h_lag,
            n_trials=n_trials,
            rf_daily=rf_arr,
        )
        if name == "WPD-PatchTransformer":
            raw_cov = float(np.mean((y_true_h >= all_q_raw[:, 0]) & (y_true_h <= all_q_raw[:, 2])) * 100.0)
            res.metrics["Raw_PI80_Coverage_pct"] = raw_cov
            res.metrics["ACI_PI80_Coverage_pct"] = res.metrics.get("PI80_Coverage_pct", raw_cov)
        results.append(res)

    always_long = backtest_single_asset(
        dates=dates_oos,
        predictions=np.ones_like(nxt_rets),
        next_day_returns=nxt_rets,
        daily_vol=dvol,
        cfg=copy.deepcopy(cfg.backtest),
        name="VolTarget-BuyHold",
        signal_scale=1.0,
        horizon_lag=h_lag,
        n_trials=n_trials,
        rf_daily=rf_arr,
    )
    results.append(always_long)

    # Factor attribution & market-regime breakdown for flagship strategy
    factors = build_proxy_factors(macro_df, dates_oos, rf_daily=rf_series, sector_etf_close=sector_etfs.get(ticker_sector))
    wpd_res = results[0]
    attribution = run_factor_attribution(wpd_res.equity_df["Strategy_Return"], factors, rf_daily=rf_series)
    regimes = compute_regime_breakdown(wpd_res.equity_df["Strategy_Return"], macro_df, rf_daily=rf_series)
    pbo_info = _compute_pbo_summary(results)

    rf_note = f", Rf={rf_series.mean()*252*100:.2f}%" if cfg.backtest.use_dynamic_rf else ""
    title = f"{ticker} — Causal Walk-Forward v3 (h={h_lag}d, {cfg.wavelet.wavelet}/L{cfg.wavelet.level}{rf_note})"
    summary_df = print_comparison_table(results, title=title)
    if pbo_info:
        logger.info("CSCV PBO=%.3f (median OOS rank=%.3f, combos=%d)", pbo_info["PBO"], pbo_info["Median_OOS_Rank"], pbo_info["N_Combos"])
    if attribution:
        logger.info(
            "Factor Attribution (WPD-PatchTransformer): AnnAlpha=%.2f%% (NW t=%.2f, p=%.3f), IR=%.2f, R2=%.3f",
            attribution["Ann_Alpha"] * 100.0, attribution["Alpha_NW_tstat"], attribution["Alpha_pval"],
            attribution["Information_Ratio"], attribution["Factor_R2"],
        )
    if "ACI_PI80_Coverage_pct" in wpd_res.metrics:
        logger.info(
            "ACI-CQR Calibration: raw PI80=%.1f%% -> calibrated PI80=%.1f%%",
            wpd_res.metrics["Raw_PI80_Coverage_pct"], wpd_res.metrics["ACI_PI80_Coverage_pct"],
        )

    rname = run_name or f"single_{ticker}"
    out_dir = Path(cfg.output_dir) / rname
    _save_run_artifacts(
        out_dir,
        summary_df,
        oos_df,
        results,
        cfg,
        run_name=rname,
        mode="single",
        extra={
            "ticker": ticker,
            "sector": ticker_sector,
            "mode": "single",
            "synthetic": synthetic,
            "n_folds": len(splits),
            "avg_rf_ann_pct": float(rf_series.mean() * 252.0 * 100.0),
            "factor_attribution": attribution,
            "regime_breakdown": regimes,
            "pbo_cscv": pbo_info,
        },
        title=title,
    )
    plot_quantile_forecast(
        dates_oos, y_true_h, all_q_cal, out_dir / "quantile_forecast.png",
        title=f"{ticker} ACI-Calibrated Probabilistic Forecast (h={h_lag}d, q10-q90)",
    )
    if cfg.wavelet.enabled and bundle.X_bands.shape[2] > 1:
        raw_log_ret = np.log(ohlcv_map[ticker]["Close"].astype(float)).diff().reindex(bundle.dates).fillna(0.0).to_numpy()
        plot_wavelet_decomposition(
            bundle.dates, raw_log_ret, bundle.X_bands[:, 0, :],
            out_dir / "wavelet_decomposition.png", ticker=ticker, level=cfg.wavelet.level,
        )
    logger.info("Saved artifacts to %s", out_dir)
    return summary_df, results


def run_panel(
    cfg: Config,
    tickers: Optional[List[str]] = None,
    max_tickers: Optional[int] = None,
    synthetic: bool = False,
    run_name: Optional[str] = None,
    include_baselines: bool = True,
    include_ablations: bool = False,
    force_refresh: bool = False,
) -> Tuple[pd.DataFrame, List[BacktestResult]]:
    """Run SOTA pooled multi-asset cross-sectional walk-forward forecasting & L/S portfolio backtest."""
    device = get_device()
    pit_df = load_pit_universe(cfg.data.pit_universe_csv) if cfg.data.pit_universe_csv else None

    sector_map: Dict[str, str] = {}
    if tickers is None:
        all_tickers: List[str] = []
        for sec, tlist in cfg.data.panel_tickers.items():
            for t in tlist:
                all_tickers.append(t)
                sector_map[t] = sec
    else:
        all_tickers = [t.upper() for t in tickers]
        for sec, tlist in cfg.data.panel_tickers.items():
            for t in tlist:
                sector_map[t] = sec
        for t in all_tickers:
            sector_map.setdefault(t, "Custom")
    if pit_df is not None:
        for t, s in zip(pit_df["Ticker"], pit_df["Sector"]):
            if s != "Unknown":
                sector_map[str(t)] = str(s)
        if tickers is None:
            all_tickers = sorted(set(pit_df["Ticker"].astype(str)))

    if max_tickers is not None:
        all_tickers = all_tickers[:max_tickers]

    logger.info(
        "Running PANEL v3 pipeline on %d tickers (device=%s, portfolio=%s, cs_attn=%s)",
        len(all_tickers), device, cfg.backtest.portfolio_method, cfg.model.use_cross_sectional_attn,
    )

    if synthetic:
        ohlcv_map, macro_df = make_synthetic_market_data(all_tickers, n_days=1200, seed=42)
        sector_etfs: Dict[str, pd.Series] = {}
    else:
        ohlcv_map = fetch_ohlcv_batch(all_tickers, cfg.data, force_refresh=force_refresh)
        if len(ohlcv_map) < 3:
            raise ValueError(f"Panel mode needs >= 3 valid tickers, got {len(ohlcv_map)}.")
        union_dates = sorted({d for df in ohlcv_map.values() for d in df.index})
        ref_idx = pd.DatetimeIndex(union_dates)
        macro_df = fetch_macro_proxies(cfg.data, reference_index=ref_idx, force_refresh=force_refresh)
        sector_etfs = fetch_sector_etfs(cfg.data, reference_index=ref_idx, force_refresh=force_refresh)

    bundles = _prepare_bundles(
        ohlcv_map, macro_df, sector_map, cfg, sector_etfs=sector_etfs, cross_sectional=True
    )
    all_dates = pd.DatetimeIndex(sorted({d for b in bundles.values() for d in b.dates}))
    max_h = max(cfg.features.horizons)
    primary_idx = cfg.features.primary_horizon_idx
    splits = make_walk_forward_splits(all_dates, cfg.cv, max_horizon=max_h)
    logger.info("Panel ready: %d tickers, %d dates, %d purged folds.", len(bundles), len(all_dates), len(splits))

    # Build wide causal return matrix for Ledoit-Wolf turnover-aware optimizer
    ret_history_panel = pd.DataFrame(
        {t: df["Close"].astype(float).pct_change() for t, df in ohlcv_map.items()}
    ).sort_index()

    use_cs = bool(cfg.model.use_cross_sectional_attn)
    oos_chunks: List[pd.DataFrame] = []
    for split in splits:
        logger.info(
            "Fold %d/%d: train=%d, val=%d, test=%d (purge=%d, embargo=%d)",
            split.fold + 1, len(splits), len(split.train_dates), len(split.val_dates),
            len(split.test_dates), split.purge_days, split.embargo_days,
        )
        fold_data = build_fold_data(
            bundles, split, seq_length=cfg.model.seq_length, primary_horizon_idx=primary_idx
        )
        meta = fold_data.test_meta_df.copy()
        meta["Fold"] = split.fold
        n_horizons = len(cfg.features.horizons)
        quantiles = tuple(cfg.model.quantiles)
        model_vt: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}

        vb, tb, _ = train_and_predict_ensemble(
            model_factory=_make_model_factory(fold_data, n_horizons, cfg),
            train_ds=fold_data.train_ds,
            val_ds=fold_data.val_ds,
            test_ds=fold_data.test_ds,
            cfg=cfg.training,
            n_horizons=n_horizons,
            primary_horizon_idx=primary_idx,
            quantiles=quantiles,
            device=device,
            label="WPD-PatchTransformer",
            cross_sectional=use_cs,
        )
        meta["pred_WPD_PatchTST"] = tb.mean[:, primary_idx]
        model_vt["WPD-PatchTransformer"] = (vb.mean[:, primary_idx], tb.mean[:, primary_idx])

        if cfg.backtest.use_multi_horizon_blend and n_horizons > 1:
            meta["pred_WPD_MultiHorizon"] = _multi_horizon_blend(tb.mean, vb.mean)

        if include_ablations:
            vb_v, tb_v, _ = train_and_predict_ensemble(
                model_factory=lambda: VanillaTransformerBaseline(
                    n_wave_channels=fold_data.n_wave_channels,
                    n_bands=fold_data.n_bands,
                    n_ctx_channels=fold_data.n_ctx_channels,
                    n_horizons=n_horizons,
                    cfg=cfg.model,
                ),
                train_ds=fold_data.train_ds,
                val_ds=fold_data.val_ds,
                test_ds=fold_data.test_ds,
                cfg=cfg.training,
                n_horizons=n_horizons,
                primary_horizon_idx=primary_idx,
                quantiles=quantiles,
                device=device,
                label="VanillaTransformer",
            )
            meta["pred_VanillaTransformer"] = tb_v.mean[:, primary_idx]

        if include_baselines:
            r_pred = fit_predict_ridge(
                fold_data.X_tab_train, fold_data.y_tab_train, fold_data.X_tab_val, fold_data.X_tab_test
            )
            meta["pred_Ridge"] = r_pred.test_pred
            model_vt["Ridge"] = (r_pred.val_pred, r_pred.test_pred)

            l_pred = fit_predict_lightgbm(
                fold_data.X_tab_train, fold_data.y_tab_train, fold_data.X_tab_val, fold_data.y_tab_val, fold_data.X_tab_test
            )
            if l_pred is not None:
                meta["pred_LightGBM"] = l_pred.test_pred
                model_vt["LightGBM"] = (l_pred.val_pred, l_pred.test_pred)

            x_pred = fit_predict_xgboost(
                fold_data.X_tab_train, fold_data.y_tab_train, fold_data.X_tab_val, fold_data.y_tab_val, fold_data.X_tab_test
            )
            if x_pred is not None:
                meta["pred_XGBoost"] = x_pred.test_pred
                model_vt["XGBoost"] = (x_pred.val_pred, x_pred.test_pred)

        if len(model_vt) > 1:
            blend_test, weights = blend_predictions_val_weighted(
                model_vt,
                fold_data.y_tab_val,
                val_dates=fold_data.val_meta_df["Date"].to_numpy(),
                mode="cross_sectional",
                shrinkage=cfg.backtest.ensemble_shrinkage,
            )
            meta["pred_Ensemble"] = blend_test
            logger.info("  Fold %d CS Ensemble weights: %s", split.fold, {k: round(v, 3) for k, v in weights.items()})

        meta = _apply_pit_filter(meta, pit_df)
        oos_chunks.append(meta)

    oos_df = pd.concat(oos_chunks, axis=0, ignore_index=True).sort_values(["Date", "Ticker"]).reset_index(drop=True)
    dates_oos = pd.DatetimeIndex(sorted(oos_df["Date"].unique()))
    rf_series = (
        extract_daily_rf_series(macro_df, dates_oos)
        if cfg.backtest.use_dynamic_rf
        else pd.Series(0.0, index=dates_oos)
    )
    h_lag = cfg.features.primary_horizon
    model_cols = [
        ("WPD-PatchTransformer", "pred_WPD_PatchTST"),
        ("WPD-MultiHorizon", "pred_WPD_MultiHorizon"),
        ("Ensemble", "pred_Ensemble"),
        ("VanillaTransformer", "pred_VanillaTransformer"),
        ("LightGBM", "pred_LightGBM"),
        ("XGBoost", "pred_XGBoost"),
        ("Ridge", "pred_Ridge"),
    ]
    active = [(n, c) for n, c in model_cols if c in oos_df.columns]
    n_trials = max(2, len(active))

    results: List[BacktestResult] = []
    for name, col in active:
        res = backtest_cross_sectional(
            df=oos_df,
            pred_col=col,
            cfg=cfg.backtest,
            name=name,
            target_col="y_model",
            ret_col="next_day_ret",
            n_trials=n_trials,
            horizon_lag=h_lag,
            rf_daily=rf_series,
            return_history_panel=ret_history_panel,
        )
        results.append(res)

    factors = build_proxy_factors(macro_df, dates_oos, rf_daily=rf_series)
    attribution = run_factor_attribution(results[0].equity_df["Strategy_Return"], factors, rf_daily=rf_series)
    regimes = compute_regime_breakdown(results[0].equity_df["Strategy_Return"], macro_df, rf_daily=rf_series)
    pbo_info = _compute_pbo_summary(results)

    title = (
        f"Cross-Sectional Panel v3 ({len(bundles)} stocks, h={h_lag}d, "
        f"{cfg.backtest.portfolio_method}, Rf={rf_series.mean()*252*100:.2f}%)"
    )
    summary_df = print_comparison_table(results, title=title)
    if pbo_info:
        logger.info("CSCV PBO=%.3f (median OOS rank=%.3f)", pbo_info["PBO"], pbo_info["Median_OOS_Rank"])

    rname = run_name or f"panel_{len(bundles)}stocks"
    out_dir = Path(cfg.output_dir) / rname
    _save_run_artifacts(
        out_dir,
        summary_df,
        oos_df,
        results,
        cfg,
        run_name=rname,
        mode="panel",
        extra={
            "n_tickers": len(bundles),
            "tickers": sorted(bundles.keys()),
            "mode": "panel",
            "synthetic": synthetic,
            "portfolio_method": cfg.backtest.portfolio_method,
            "avg_rf_ann_pct": float(rf_series.mean() * 252.0 * 100.0),
            "factor_attribution": attribution,
            "regime_breakdown": regimes,
            "pbo_cscv": pbo_info,
        },
        title=title,
    )
    logger.info("Saved panel artifacts to %s", out_dir)
    return summary_df, results


def run_predict_live(
    cfg: Config,
    tickers: List[str],
    synthetic: bool = False,
    log_file: Optional[str | Path] = None,
) -> pd.DataFrame:
    """Train on latest history and emit timestamped forward paper-trading forecasts.

    Appends forecasts to ``outputs/paper_trades.csv`` (default) so forward predictions
    can be scored strictly out-of-sample once their horizon matures.
    """
    device = get_device()
    syms = [t.upper() for t in tickers]
    sector_map = {t: sec for sec, tlist in cfg.data.panel_tickers.items() for t in tlist}
    for s in syms:
        sector_map.setdefault(s, "Custom")

    if synthetic:
        ohlcv_map, macro_df = make_synthetic_market_data(syms, n_days=600, seed=42)
        sector_etfs: Dict[str, pd.Series] = {}
    else:
        ohlcv_map = fetch_ohlcv_batch(syms, cfg.data)
        union_dates = sorted({d for df in ohlcv_map.values() for d in df.index})
        ref_idx = pd.DatetimeIndex(union_dates)
        macro_df = fetch_macro_proxies(cfg.data, reference_index=ref_idx)
        sector_etfs = fetch_sector_etfs(cfg.data, reference_index=ref_idx)

    # Labeled bundles for training + unlabeled bundles (includes latest live close t!)
    train_bundles = _prepare_bundles(
        ohlcv_map, macro_df, sector_map, cfg, sector_etfs=sector_etfs, cross_sectional=len(syms) >= 3, include_targets=True
    )
    live_bundles = _prepare_bundles(
        ohlcv_map, macro_df, sector_map, cfg, sector_etfs=sector_etfs, cross_sectional=len(syms) >= 3, include_targets=False
    )

    all_dates = pd.DatetimeIndex(sorted({d for b in train_bundles.values() for d in b.dates}))
    max_h = max(cfg.features.horizons)
    primary_idx = cfg.features.primary_horizon_idx
    n_h = len(cfg.features.horizons)

    # Carve out a purged validation tail from labeled data for early stopping & CQR margin
    val_len = max(40, int(len(all_dates) * 0.15))
    val_dates = all_dates[-val_len:-1]
    placeholder_test = all_dates[-1:]
    tr_dates = all_dates[: max(40, len(all_dates) - val_len - max_h)]

    from wpd_transformer.dataset import WalkForwardSplit

    split = WalkForwardSplit(
        fold=0,
        train_dates=tr_dates,
        val_dates=val_dates,
        test_dates=placeholder_test,  # disjoint placeholder; live inference runs directly on latest row
        purge_days=max_h,
        embargo_days=0,
    )
    fd = build_fold_data(train_bundles, split, seq_length=cfg.model.seq_length, primary_horizon_idx=primary_idx)
    model = _make_model_factory(fd, n_h, cfg)()
    res = train_single_model(
        model=model,
        train_ds=fd.train_ds,
        val_ds=fd.val_ds,
        cfg=cfg.training,
        n_horizons=n_h,
        primary_horizon_idx=primary_idx,
        quantiles=tuple(cfg.model.quantiles),
        device=device,
        seed=cfg.training.seeds[0] if cfg.training.seeds else 42,
    )
    val_pred, _ = predict_dataset(res.model, fd.val_ds, batch_size=256, device=device)
    cqr_margin = fit_conformal_margin(
        val_pred.quantiles[:, primary_idx, :], fd.y_tab_val, alpha=cfg.backtest.conformal_alpha
    )
    val_std = max(float(np.std(val_pred.mean[:, primary_idx])), 1e-6)

    import torch

    rows = []
    issued_at = datetime.now(timezone.utc).isoformat()
    res.model.eval()
    for t in sorted(live_bundles.keys()):
        if t not in fd.ticker_to_id:
            continue
        lb = live_bundles[t]
        if len(lb.dates) < cfg.model.seq_length:
            continue
        sl = cfg.model.seq_length
        xb_raw = lb.X_bands[-sl:]
        xc_raw = lb.X_context[-sl:]
        xb_s = fd.bands_scaler.transform(xb_raw.reshape(sl, -1)).reshape(1, sl, fd.n_wave_channels, fd.n_bands)
        xc_s = fd.ctx_scaler.transform(xc_raw).reshape(1, sl, fd.n_ctx_channels)
        tid = torch.tensor([fd.ticker_to_id[t]], dtype=torch.long, device=device)
        sid = torch.tensor([fd.sector_to_id[lb.sector]], dtype=torch.long, device=device)
        with torch.no_grad():
            out = res.model(
                torch.tensor(xb_s, dtype=torch.float32, device=device),
                torch.tensor(xc_s, dtype=torch.float32, device=device),
                ticker_id=tid,
                sector_id=sid,
            )
        pred_m = float(out["mean"][0, primary_idx].cpu().item())
        q_raw = out["quantiles"][0, primary_idx].cpu().numpy()
        p_up = float(torch.sigmoid(out["dir_logit"][0, primary_idx]).cpu().item())
        z_sig = pred_m / val_std
        dvol = float(lb.daily_vol[-1])
        pos = float(np.clip(np.tanh(z_sig) * (cfg.backtest.target_volatility / np.sqrt(252.0)) / max(dvol, 0.002), -cfg.backtest.max_leverage, cfg.backtest.max_leverage))
        if abs(z_sig) < cfg.backtest.signal_deadzone:
            pos = 0.0
        q10_aci = float(min(q_raw[0] - cqr_margin, q_raw[1] - 1e-4))
        q50_val = float(q_raw[1])
        q90_aci = float(max(q_raw[2] + cqr_margin, q_raw[1] + 1e-4))
        rows.append(
            {
                "issued_at_utc": issued_at,
                "as_of_date": str(lb.dates[-1].date()),
                "ticker": t,
                "horizon_days": cfg.features.primary_horizon,
                "pred_vol_norm_ret": pred_m,
                "q10_aci": q10_aci,
                "q50": q50_val,
                "q90_aci": q90_aci,
                "prob_up": p_up,
                "daily_vol": dvol,
                "suggested_pos": pos,
            }
        )

    out_df = pd.DataFrame(rows)
    target_path = Path(log_file) if log_file else Path(cfg.output_dir) / "paper_trades.csv"
    target_path.parent.mkdir(parents=True, exist_ok=True)
    header = not target_path.exists()
    out_df.to_csv(target_path, mode="a", header=header, index=False)
    print(f"\n=== Live Forward Forecasts (saved to {target_path}) ===")
    if not out_df.empty:
        print(out_df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    return out_df


def run_tune(
    cfg: Config,
    ticker: Optional[str] = None,
    n_trials: int = 12,
    synthetic: bool = False,
) -> Dict[str, object]:
    """Run leak-free Optuna hyperparameter search on the first fold's inner train/val split only."""
    try:
        import optuna
    except ImportError as exc:
        raise ImportError("Optuna is required for tuning: pip install optuna") from exc

    ticker = (ticker or cfg.data.default_ticker).upper()
    device = get_device()
    if synthetic:
        ohlcv_map, macro_df = make_synthetic_market_data([ticker], n_days=1200, seed=42)
        sector_etfs: Dict[str, pd.Series] = {}
    else:
        ohlcv_map = fetch_ohlcv_batch([ticker], cfg.data)
        macro_df = fetch_macro_proxies(cfg.data, reference_index=ohlcv_map[ticker].index)
        sector_etfs = fetch_sector_etfs(cfg.data, reference_index=ohlcv_map[ticker].index)

    bundles = _prepare_bundles(ohlcv_map, macro_df, {ticker: "Single"}, cfg, sector_etfs=sector_etfs)
    splits = make_walk_forward_splits(bundles[ticker].dates, cfg.cv, max_horizon=max(cfg.features.horizons))
    primary_idx = cfg.features.primary_horizon_idx
    fold0 = build_fold_data(bundles, splits[0], seq_length=cfg.model.seq_length, primary_horizon_idx=primary_idx)

    def objective(trial: "optuna.Trial") -> float:
        m_cfg = copy.deepcopy(cfg.model)
        t_cfg = copy.deepcopy(cfg.training)
        m_cfg.d_model = trial.suggest_categorical("d_model", [32, 64, 96])
        m_cfg.nhead = trial.suggest_categorical("nhead", [2, 4])
        m_cfg.num_layers = trial.suggest_int("num_layers", 1, 3)
        m_cfg.dropout = trial.suggest_float("dropout", 0.1, 0.4)
        m_cfg.patch_len = trial.suggest_categorical("patch_len", [4, 8, 12])
        m_cfg.patch_stride = max(2, m_cfg.patch_len // 2)
        t_cfg.lr = trial.suggest_float("lr", 2e-4, 3e-3, log=True)
        t_cfg.weight_decay = trial.suggest_float("weight_decay", 1e-4, 5e-2, log=True)
        t_cfg.ic_loss_weight = trial.suggest_float("ic_loss_weight", 0.0, 0.8)
        t_cfg.epochs = min(20, cfg.training.epochs)
        t_cfg.seeds = [42]

        _, _, train_results = train_and_predict_ensemble(
            model_factory=lambda: WPDPatchTransformer(
                n_wave_channels=fold0.n_wave_channels,
                n_bands=fold0.n_bands,
                n_ctx_channels=fold0.n_ctx_channels,
                n_horizons=len(cfg.features.horizons),
                cfg=m_cfg,
            ),
            train_ds=fold0.train_ds,
            val_ds=fold0.val_ds,
            test_ds=fold0.val_ds,  # NEVER touch fold0.test_ds during tuning!
            cfg=t_cfg,
            n_horizons=len(cfg.features.horizons),
            primary_horizon_idx=primary_idx,
            quantiles=tuple(m_cfg.quantiles),
            device=device,
            label=f"trial-{trial.number}",
        )
        return float(train_results[0].best_val_score)

    study = optuna.create_study(direction="minimize")
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    out_dir = Path(cfg.output_dir) / f"tune_{ticker}"
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "best_params.json").open("w", encoding="utf-8") as f:
        json.dump({"best_val_score": study.best_value, "best_params": study.best_params}, f, indent=2)
    logger.info("Optuna best val score: %.4f | params: %s", study.best_value, study.best_params)
    return study.best_params
