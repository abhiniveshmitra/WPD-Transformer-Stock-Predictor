"""Backward-compatible CLI entrypoint for WPD-Transformer Stock Predictor v3.0.

Usage:
    python stock_predictor.py single --ticker MSFT
    python stock_predictor.py panel --max-tickers 20 --portfolio hysteresis
    python stock_predictor.py predict-live --tickers MSFT,AAPL
    python stock_predictor.py tune --ticker MSFT --trials 12

All core logic now lives in the modular ``wpd_transformer`` package under ``src/``.
"""

from __future__ import annotations

import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from wpd_transformer.cli import main as cli_main  # noqa: E402
from wpd_transformer.config import load_config  # noqa: E402
from wpd_transformer.pipeline import run_panel, run_single  # noqa: E402


def run_pipeline(ticker: str = "MSFT", synthetic: bool = False, **_: object):
    """Legacy wrapper delegating to the v2.0 leak-free walk-forward pipeline."""
    cfg_path = Path(__file__).resolve().parent / "configs" / "default.yaml"
    cfg = load_config(cfg_path if cfg_path.exists() else None)
    summary_df, _ = run_single(cfg, ticker=ticker, synthetic=synthetic)
    return summary_df


def automate_testing(max_tickers: int = 20, synthetic: bool = False, **_: object):
    """Legacy wrapper delegating to the v2.0 pooled multi-asset panel pipeline."""
    cfg_path = Path(__file__).resolve().parent / "configs" / "default.yaml"
    cfg = load_config(cfg_path if cfg_path.exists() else None)
    summary_df, _ = run_panel(cfg, max_tickers=max_tickers, synthetic=synthetic)
    return summary_df


if __name__ == "__main__":
    # Default to `single --ticker MSFT` if run with no arguments
    argv = sys.argv[1:] if len(sys.argv) > 1 else ["single", "--ticker", "MSFT"]
    raise SystemExit(cli_main(argv))
