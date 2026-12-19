"""Command-line interface for WPD-Transformer Stock Predictor v3.0."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import List, Optional

from wpd_transformer.config import load_config
from wpd_transformer.pipeline import run_panel, run_predict_live, run_single, run_tune


def _add_common_flags(p: argparse.ArgumentParser) -> None:
    p.add_argument("--start-date", type=str, default=None)
    p.add_argument("--horizon", type=int, default=None)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--folds", type=int, default=None)
    p.add_argument("--seeds", type=str, default=None, help="Comma-separated RNG seeds, e.g. 42,1337")
    p.add_argument("--wavelet", type=str, default=None)
    p.add_argument("--level", type=int, default=None)
    p.add_argument("--d-model", type=int, default=None)
    p.add_argument("--layers", type=int, default=None)
    p.add_argument("--dropout", type=float, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--target-type", type=str, default=None, choices=["raw", "excess", "vol_norm", "excess_vol_norm", "sector_excess_vol_norm"])
    p.add_argument("--learnable-wavelet", action="store_true", help="Fine-tune causal MODWPT filter bank end-to-end.")
    p.add_argument("--no-wpd", action="store_true")
    p.add_argument("--no-rf", action="store_true", help="Use Rf=0 instead of causal ^IRX T-bill yield.")
    p.add_argument("--with-earnings", action="store_true", help="Include strictly past earnings proximity features.")
    p.add_argument("--with-sec", action="store_true", help="Include filing-date-lagged SEC EDGAR fundamentals.")
    p.add_argument("--mlflow", action="store_true", help="Mirror experiment logs to MLflow if installed.")
    p.add_argument("--synthetic", action="store_true", help="Run offline on synthetic market data.")
    p.add_argument("--refresh-cache", action="store_true")
    p.add_argument("--run-name", type=str, default=None)
    p.add_argument("--output-dir", type=str, default=None)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="wpd-stock",
        description="Strictly Causal Wavelet Packet Patch Transformer v3.0 for equity forecasting & backtesting.",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to YAML config file (default: configs/default.yaml if present, else built-in defaults).",
    )
    parser.add_argument("--log-level", type=str, default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])

    sub = parser.add_subparsers(dest="command", required=True)

    # Single-asset mode
    p_single = sub.add_parser("single", help="Purged walk-forward forecast & backtest for a single ticker.")
    p_single.add_argument("--ticker", type=str, default="MSFT")
    p_single.add_argument("--no-baselines", action="store_true")
    p_single.add_argument("--no-ablations", action="store_true")
    p_single.add_argument("--with-chronos", action="store_true", help="Run optional Chronos zero-shot benchmark if installed.")
    _add_common_flags(p_single)

    # Multi-asset pooled panel mode
    p_panel = sub.add_parser("panel", help="Pooled cross-sectional multi-asset learning & L/S portfolio backtest.")
    p_panel.add_argument("--tickers", type=str, default=None, help="Comma-separated tickers; omits to use config universe.")
    p_panel.add_argument("--max-tickers", type=int, default=None)
    p_panel.add_argument("--pit-universe", type=str, default=None, help="CSV with (Date, Ticker, Sector, InUniverse).")
    p_panel.add_argument("--portfolio", type=str, default=None, choices=["equal_topk", "hysteresis", "mvo_turnover"])
    p_panel.add_argument("--cross-sectional-attn", action="store_true", help="Enable stock-to-stock attention per date.")
    p_panel.add_argument("--no-baselines", action="store_true")
    p_panel.add_argument("--with-ablations", action="store_true")
    _add_common_flags(p_panel)

    # Live forward paper-trading inference
    p_live = sub.add_parser("predict-live", help="Generate live forward ACI-calibrated forecasts & append paper_trades.csv.")
    p_live.add_argument("--tickers", type=str, default="MSFT")
    p_live.add_argument("--log-file", type=str, default=None)
    _add_common_flags(p_live)

    # Hyperparameter tuning mode
    p_tune = sub.add_parser("tune", help="Leak-free Optuna hyperparameter search on inner validation split.")
    p_tune.add_argument("--ticker", type=str, default="MSFT")
    p_tune.add_argument("--trials", type=int, default=12)
    p_tune.add_argument("--synthetic", action="store_true")
    p_tune.add_argument("--output-dir", type=str, default=None)

    return parser


def _apply_common_overrides(cfg, args) -> None:
    if getattr(args, "start_date", None):
        cfg.data.start_date = args.start_date
    if getattr(args, "horizon", None) is not None:
        h = int(args.horizon)
        if h not in cfg.features.horizons:
            cfg.features.horizons = sorted(set(cfg.features.horizons + [h]))
        cfg.features.primary_horizon = h
        cfg.backtest.rebalance_every = h
    if getattr(args, "epochs", None) is not None:
        cfg.training.epochs = int(args.epochs)
    if getattr(args, "folds", None) is not None:
        cfg.cv.n_splits = int(args.folds)
    if getattr(args, "seeds", None):
        cfg.training.seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    if getattr(args, "wavelet", None):
        cfg.wavelet.wavelet = args.wavelet
    if getattr(args, "level", None) is not None:
        cfg.wavelet.level = int(args.level)
    if getattr(args, "d_model", None) is not None:
        cfg.model.d_model = int(args.d_model)
    if getattr(args, "layers", None) is not None:
        cfg.model.num_layers = int(args.layers)
    if getattr(args, "dropout", None) is not None:
        cfg.model.dropout = float(args.dropout)
    if getattr(args, "batch_size", None) is not None:
        cfg.training.batch_size = int(args.batch_size)
    if getattr(args, "lr", None) is not None:
        cfg.training.lr = float(args.lr)
    if getattr(args, "target_type", None):
        cfg.features.target_type = args.target_type
    if getattr(args, "learnable_wavelet", False):
        cfg.model.use_learnable_wavelet = True
    if getattr(args, "no_wpd", False):
        cfg.wavelet.enabled = False
    if getattr(args, "no_rf", False):
        cfg.backtest.use_dynamic_rf = False
    if getattr(args, "with_earnings", False):
        cfg.data.use_earnings_events = True
    if getattr(args, "with_sec", False):
        cfg.data.use_sec_fundamentals = True
    if getattr(args, "mlflow", False):
        cfg.backtest.use_mlflow = True
    if getattr(args, "pit_universe", None):
        cfg.data.pit_universe_csv = args.pit_universe
    if getattr(args, "portfolio", None):
        cfg.backtest.portfolio_method = args.portfolio
    if getattr(args, "cross_sectional_attn", False):
        cfg.model.use_cross_sectional_attn = True
    if getattr(args, "output_dir", None):
        cfg.output_dir = args.output_dir


def main(argv: Optional[List[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )

    cfg_path = args.config
    if cfg_path is None and Path("configs/default.yaml").exists():
        cfg_path = "configs/default.yaml"
    cfg = load_config(cfg_path)
    _apply_common_overrides(cfg, args)

    if args.command == "single":
        run_single(
            cfg=cfg,
            ticker=args.ticker,
            synthetic=args.synthetic,
            run_name=args.run_name,
            include_baselines=not args.no_baselines,
            include_ablations=not args.no_ablations,
            include_foundation=args.with_chronos,
            force_refresh=args.refresh_cache,
        )
    elif args.command == "panel":
        tickers = [t.strip().upper() for t in args.tickers.split(",") if t.strip()] if args.tickers else None
        run_panel(
            cfg=cfg,
            tickers=tickers,
            max_tickers=args.max_tickers,
            synthetic=args.synthetic,
            run_name=args.run_name,
            include_baselines=not args.no_baselines,
            include_ablations=args.with_ablations,
            force_refresh=args.refresh_cache,
        )
    elif args.command == "predict-live":
        tickers = [t.strip().upper() for t in args.tickers.split(",") if t.strip()]
        run_predict_live(cfg=cfg, tickers=tickers, synthetic=args.synthetic, log_file=args.log_file)
    elif args.command == "tune":
        run_tune(cfg=cfg, ticker=args.ticker, n_trials=args.trials, synthetic=args.synthetic)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
