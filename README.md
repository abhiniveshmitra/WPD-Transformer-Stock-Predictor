# WPD-Transformer Stock Predictor v3.0

[![CI](https://github.com/abhiniveshmitra/WPD-Transformer-Stock-Predictor/actions/workflows/ci.yml/badge.svg)](https://github.com/abhiniveshmitra/WPD-Transformer-Stock-Predictor/actions/workflows/ci.yml)

A **strictly causal**, research-grade quantitative equity forecasting framework combining **Maximal Overlap Discrete Wavelet Packet Transform (MODWPT)** (fixed or end-to-end learnable) with a **Dual-Stream Spectral-Temporal Patch Transformer**, **Adaptive Conformalized Quantile Regression (ACI-CQR)**, purged walk-forward & **Combinatorial Purged Cross-Validation (CPCV/PBO)**, turnover-aware portfolio construction, dynamic risk-free-rate excess returns, Newey-West factor attribution, strong tabular/statistical baselines, and live forward paper-trading inference.

> **Research disclaimer:** For quantitative ML research and education only — not financial advice. See [MODEL_CARD.md](MODEL_CARD.md) for full intended-use, survivorship-bias, and execution-risk disclosures.

---

## Highlights (v1 → v3.0 Evolution)

| Area | Legacy v1 | v3.0 |
|---|---|---|
| **Wavelet Causality** | Full-split symmetric `pywt.WaveletPacket` (**leaked future observations backward**) | Strictly **causal sequency-ordered MODWPT** (backward-only à trous FIR filter bank) + optional end-to-end **`LearnableCausalMODWPT`** with QMF orthogonality regularizer; verified to `0.0` future sensitivity by perturbation proofs |
| **Target & Features** | Raw `Close`/`MA`/`CPI`, per-`(t, feature)` `MinMaxScaler`, accidental 1-day target gap (`t+2`), hardcoded `FRED_API_KEY` | **Stationary, scale-invariant** features, exact `log(C_{t+h}/C_t)` targets (`h=[1, 5, 20]`), zero-API-key `yfinance` macro proxies + **SPDR sector ETFs** (`sector_excess_vol_norm`), optional lag-shifted FRED, past earnings proximity, filing-date-lagged SEC EDGAR XBRL, and `--pit-universe` CSV support |
| **Architecture** | Vanilla Post-LN `nn.TransformerEncoder` + ReLU + MSE | **Dual-Stream `WPDPatchTransformer`**: RevIN, regime-conditioned frequency-band gating, overlapping temporal patches, Pre-RMSNorm + RoPE + causal SDPA + SwiGLU + LayerScale + DropPath, pool-then-project cross-band spectral attention, ticker/sector embeddings, optional **cross-stock attention**, and non-crossing quantiles (`q10 ≤ q50 ≤ q90`) |
| **Uncertainty Calibration** | Uncalibrated point predictions | Strictly causal **ACI-CQR** (horizon-delayed feedback) + static split-CQR margins for live forecasts |
| **Validation & Stats** | 2y splits (~8 test days), zero costs, no baselines, `5230%` format bug | **Purged & embargoed walk-forward CV**, **CPCV & CSCV PBO**, **dynamic `^IRX` T-bill Rf**, **Newey-West HAC t-stats/p-values**, **PSR/DSR**, **factor attribution & bull/bear/VIX regime breakdown**, vs `Ridge`, `LightGBM`, `XGBoost`, `VanillaTransformer`, `PatchTST-NoWPD`, `AR(1)`, `TS-Momentum20d`, and optional zero-shot **Chronos** |
| **Portfolio Construction** | Naive `sign(pred)` every day, zero TC | Explicit bps TC/slippage/short borrow, vol targeting, **multi-horizon `[1,5,20]` blending**, **shrunk cross-sectional validation-IC ensembling**, **rank-hysteresis buffers**, and **Ledoit-Wolf SLSQP MVO with smooth L1 turnover penalty** |
| **MLOps & Reproducibility** | Single 861-line script, blocking `plt.show()`, no tests | Modular `src/wpd_transformer/` package, `wpd-stock` CLI (`single`, `panel`, `predict-live`, `tune`), JSONL + optional MLflow tracking, headless plots, GitHub Actions CI, `MODEL_CARD.md`, and **62 pytest tests** |

---

## Installation

```bash
git clone https://github.com/abhiniveshmitra/WPD-Transformer-Stock-Predictor.git
cd WPD-Transformer-Stock-Predictor

python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows:     .venv\Scripts\Activate.ps1

pip install -e ".[all]"
# Optional extras:
#   pip install -e ".[foundation]"   # Amazon Chronos zero-shot benchmark
#   pip install -e ".[tracking]"     # MLflow experiment mirroring
```

Optional FRED macro data (not required; free `yfinance` proxies are used by default):

```bash
export FRED_API_KEY="your_key_here"   # or place in .env
```

---

## CLI Usage

Artifacts (CSV summaries, out-of-sample predictions, JSON diagnostics including factor attribution/PBO, YAML config snapshot, and headless PNG charts) are saved under `outputs/<run_name>/` and logged to `outputs/experiments.jsonl`.

```bash
# 1. Single-stock purged walk-forward benchmark (with baselines, ablations, ACI-CQR, Rf & attribution)
wpd-stock single --ticker MSFT --d-model 32 --layers 2 --epochs 25 --seeds 42,1337 --folds 4

# 2. Multi-asset pooled panel with sector ETFs, hysteresis buffer (or mvo_turnover), and cross-stock attention
wpd-stock panel --tickers MSFT,LLY,JPM,AMZN,CAT,XOM,NEE,PG,META,LIN --portfolio hysteresis --cross-sectional-attn

# 3. Full 100-stock universe (GPU recommended) with optional point-in-time historical membership CSV
wpd-stock panel --folds 4 --epochs 40 --seeds 42,1337 --pit-universe path/to/pit_universe.csv

# 4. End-to-end learnable causal wavelet filter bank & sector-neutral residual target
wpd-stock single --ticker MSFT --learnable-wavelet --target-type sector_excess_vol_norm

# 5. Live forward paper-trading inference (appends ACI-calibrated forecasts to outputs/paper_trades.csv)
wpd-stock predict-live --tickers MSFT,AAPL --d-model 32 --layers 1 --epochs 10 --seeds 42

# 6. Leak-free Optuna hyperparameter tuning (inner validation split only)
wpd-stock tune --ticker MSFT --trials 20

# 7. Offline synthetic smoke run & full test suite (includes causality proofs)
wpd-stock single --ticker TEST --synthetic --epochs 3 --folds 2
pytest -v
```

Backward-compatible entrypoint `python stock_predictor.py ...` also delegates directly to `wpd-stock`.

---

## Verified Out-of-Sample Benchmarks

### Single-Asset Walk-Forward (v2.0 baseline, `Rf = 0`): `MSFT` (4 folds, Nov 2022 – Nov 2026, 1,008 OOS days, `h=5d`, 7 bps/side + 50 bps/yr borrow, 2 seeds)

| Model | AnnRet% | Vol% | Sharpe (Net) | Sortino | MaxDD% | RankIC | DirAcc% | PSR | DSR | AnnTO | PI80% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **WPD-PatchTransformer** | 6.72% | **7.01%** | **0.964** | **1.532** | **-8.17%** | **0.115** | 50.10% | **0.975** | **0.708** | 5.22 | 67.8% |
| LightGBM | 10.10% | 16.47% | 0.666 | 0.967 | -26.44% | 0.071 | 50.99% | 0.908 | 0.478 | 2.28 | — |
| VolTarget-BuyHold | 7.97% | 13.06% | 0.653 | 0.946 | -20.96% | — | — | 0.903 | 0.467 | 1.49 | — |
| Ensemble | 9.30% | 16.15% | 0.631 | 0.914 | -26.67% | 0.065 | 51.19% | 0.896 | 0.450 | 2.30 | — |
| XGBoost | 5.62% | 14.67% | 0.446 | 0.632 | -25.95% | 0.040 | 50.10% | 0.812 | 0.311 | 3.64 | — |
| VanillaTransformer | 3.82% | 10.56% | 0.408 | 0.550 | -18.62% | 0.053 | 50.20% | 0.789 | 0.287 | 3.83 | — |
| Ridge | 3.55% | 11.77% | 0.355 | 0.488 | -22.76% | 0.056 | 49.80% | 0.759 | 0.252 | 3.61 | — |
| PatchTST-NoWPD | 2.21% | 8.65% | 0.296 | 0.402 | -14.67% | 0.015 | 48.51% | 0.720 | 0.217 | 4.96 | — |

- Wavelet ablation: causal MODWPT improved RankIC `0.015` → `0.115` and Net Sharpe `0.296` → `0.964` (`WPD-PatchTransformer` vs `PatchTST-NoWPD`).
- Architecture ablation: Net Sharpe rose `0.408` → `0.964` (`WPD-PatchTransformer` vs `VanillaTransformer`) on identical causal inputs.
- Return NW `t = 2.07` (`p = 0.039`), IC NW `t = 2.78` (`p = 0.0054`); raw MSFT buy-and-hold benchmark had Sharpe `0.819`, MaxDD `-34.50%`, Vol `26.57%`.

### Cross-Sectional Panel (v3.0, `hysteresis`, Sector ETFs, **Dynamic `^IRX` Rf = 3.92%**): 10-Stock Basket (2 folds, Nov 2024 – Nov 2026, 504 OOS days, 1 seed)

Command: `wpd-stock panel --tickers MSFT,LLY,JPM,AMZN,CAT,XOM,NEE,PG,META,LIN --d-model 32 --layers 1 --epochs 12 --seeds 42 --folds 2 --batch-size 256`

| Model | AnnRet% | Vol% | Sharpe (Net, excess `Rf`) | Sharpe (Gross) | Sortino | MaxDD% | RankIC | DirAcc% | PSR | DSR | AnnTO |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **WPD-MultiHorizon** | **3.42%** | 15.36% | **0.040** | 0.212 | **0.059** | **-16.01%** | **0.022** | **50.95%** | **0.523** | **0.107** | **17.00** |
| WPD-PatchTransformer | 3.14% | 15.59% | 0.024 | **0.220** | 0.035 | -21.06% | 0.014 | 50.58% | 0.514 | 0.103 | 20.00 |
| XGBoost | 0.54% | 13.09% | -0.193 | 0.072 | -0.280 | -30.27% | 0.018 | 50.91% | 0.393 | 0.058 | 23.00 |
| Ensemble (CS shrunk) | -0.69% | 14.71% | -0.241 | 0.018 | -0.363 | -29.93% | 0.018 | 50.83% | 0.368 | 0.052 | 25.38 |
| LightGBM | -2.00% | 13.54% | -0.371 | -0.106 | -0.512 | -25.34% | -0.006 | 50.48% | 0.300 | 0.034 | 23.88 |
| Ridge | -8.07% | 15.07% | -0.743 | -0.503 | -1.080 | -21.24% | -0.001 | 50.46% | 0.151 | 0.010 | 24.13 |

**Why these v3.0 diagnostics matter:**
- **Hysteresis buffer** cut turnover from `~30.4×/yr` (v2 equal top-K) down to **`20.0×/yr`** (`17.0×/yr` for `WPD-MultiHorizon`).
- **Multi-horizon `[1, 5, 20]` blending** beat single-horizon `h=5` across RankIC (`0.014` → `0.022`), MaxDD (`-21.1%` → `-16.0%`), DirAcc, Sharpe, and turnover.
- **Dynamic `Rf = 3.92%`** and **CSCV `PBO = 0.914`** honestly show that a 10-stock, 2-fold, 1-seed basket does *not* provide statistically decisive alpha over T-bills — preventing false confidence before scaling to a larger survivorship-free universe on GPU.

---

## Project Structure

```
├── .github/workflows/ci.yml          # GitHub Actions CI (flake8 + pytest on Python 3.11/3.12)
├── configs/default.yaml              # Reproducible YAML configuration
├── MODEL_CARD.md                     # Transparent model card & risk disclosures
├── src/wpd_transformer/
│   ├── config.py                     # Typed dataclass configs & SPDR sector ETF map
│   ├── data.py                       # yfinance, sector ETFs, ^IRX Rf, FRED, earnings, SEC EDGAR, PIT loader
│   ├── wavelets.py                   # Strictly causal MODWPT & rolling WPD + causality verifier
│   ├── features.py                   # Stationary features, sector-excess targets, CS z-scoring
│   ├── dataset.py                    # Purged/embargoed walk-forward CV & lazy sequence Dataset
│   ├── conformal.py                  # Strictly causal ACI-CQR interval calibration
│   ├── cpcv.py                       # Combinatorial Purged CV & CSCV PBO
│   ├── attribution.py                # Newey-West factor attribution & regime breakdown
│   ├── portfolio.py                  # Rank-hysteresis buffers & Ledoit-Wolf MVO turnover optimizer
│   ├── tracking.py                   # JSONL + optional MLflow experiment tracker
│   ├── losses.py                     # Huber + Pearson IC + Pinball + Directional BCE
│   ├── train.py                      # AdamW, cosine warmup, EMA, AMP, CS batch sampler, multi-seed
│   ├── backtest.py                   # Cost-aware single-asset & cross-sectional backtester
│   ├── visualization.py              # Headless equity, drawdown, comparison, PI80 & WPD plots
│   ├── pipeline.py                   # single, panel, predict-live & tune orchestration
│   ├── cli.py                        # `wpd-stock` command-line entrypoint
│   └── models/
│       ├── layers.py                 # RevIN, RMSNorm, SwiGLU, RoPE, GRN, DropPath, SDPA
│       ├── learnable_wavelet.py      # End-to-end differentiable causal MODWPT filter bank
│       ├── wpd_patch_transformer.py  # Flagship WPDPatchTransformer & VanillaTransformerBaseline
│       ├── baselines.py              # RidgeCV, LightGBM, XGBoost & shrunk CS Ensemble
│       └── foundation.py             # AR(1), TS-Momentum20d & optional Chronos zero-shot adapter
├── tests/                            # 62 unit, math, causality & smoke tests
├── stock_predictor.py                # Backward-compatible CLI/wrapper entrypoint
├── pyproject.toml
└── requirements.txt
```
