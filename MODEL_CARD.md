# Model Card: WPD-PatchTransformer v3.0

## Model Overview
- **Architecture:** Dual-stream Spectral-Temporal Patch Transformer combining strictly causal sequency-ordered MODWPT (or optional end-to-end learnable causal MODWPT filter banks), RevIN, regime-conditioned frequency-band gating, Pre-RMSNorm + RoPE + causal SDPA + SwiGLU temporal patches, cross-band spectral attention, optional cross-stock attention, and ticker/sector embeddings.
- **Outputs:** Multi-horizon (`[1, 5, 20]` trading days) expected vol-normalized excess returns, non-crossing quantile intervals (`q10 ≤ q50 ≤ q90`) calibrated causally via Adaptive Conformalized Quantile Regression (ACI-CQR), and directional probability logits `P(r > 0)`.
- **Loss:** Weighted multi-horizon Huber + differentiable Pearson IC + quantile pinball + directional BCE (+ optional QMF orthogonality regularizer for learnable wavelets).

## Intended Use & Out-of-Scope Uses
- **Intended for:** Academic research, quantitative ML education, feature/architecture ablation studies, and forward paper-trading evaluation (`wpd-stock predict-live`).
- **Not intended for:** Autonomous live capital deployment without independent risk controls, survivorship-bias-free historical data licensing, broker execution simulation, and legal/compliance review. Not financial advice.

## Data Sources
- **Market OHLCV & cross-asset macro proxies:** Yahoo Finance (`yfinance`) — `^VIX`, `^TNX`, `^IRX`, `^TYX`, `SPY`, `QQQ`, `TLT`, `HYG`, `GLD`, `DX-Y.NYB`, `CL=F`, plus SPDR sector ETFs (`XLK`, `XLV`, `XLF`, `XLY`, `XLI`, `XLE`, `XLU`, `XLP`, `XLC`, `XLB`).
- **Optional sources:** FRED macro series (via `FRED_API_KEY` env var with conservative publication-lag shifts), past realized earnings dates, filing-date-lagged SEC EDGAR XBRL fundamentals, and user-supplied point-in-time constituent CSVs (`--pit-universe`).

## Leakage & Validation Controls
1. **Wavelet causality:** Backward-only à trous FIR filter bank (`causal_modwpt` & `LearnableCausalMODWPT`), verified to `0.0` future sensitivity by perturbation tests in `tests/test_causality.py` and `tests/test_v3_upgrades.py`.
2. **Feature & scaling causality:** Stationary ratios/log-returns only; causal `ffill`-only alignment; `RobustScaler` fit strictly on training dates; `^IRX` risk-free yield lagged 1 trading day.
3. **Target & CV hygiene:** Exact aligned `log(C_{t+h}/C_t)` targets; purged & embargoed walk-forward CV (`purge = max_horizon`, `embargo = 5d`); inner-val-only Optuna tuning; horizon-delayed ACI conformal feedback.
4. **Backtesting realism:** Explicit transaction costs, slippage, short borrow fees, volatility targeting, rank-hysteresis / Ledoit-Wolf turnover-aware portfolio construction, dynamic `^IRX` excess-return Sharpe, Newey-West HAC t-stats, PSR, DSR, CSCV PBO, and factor attribution.

## Known Limitations & Risks
- **Survivorship bias:** Default `panel_tickers` list reflects current large-cap S&P leaders unless `--pit-universe` is supplied with historical membership.
- **Finite-sample variance:** Single-ticker and small-basket runs (`N ≤ 20`) yield modest DSR; larger multi-seed GPU runs across 50–500 stocks are required for robust statistical power.
- **Execution & market impact:** Constant bps slippage/borrow assumptions do not model borrow availability, earnings gap slippage, intraday fills, or capacity limits.
