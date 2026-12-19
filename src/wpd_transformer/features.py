"""Stationary, strictly causal feature engineering and multi-horizon target builder.

All features at close t depend solely on information available on or before close t.
No raw non-stationary price levels (Close, Open, MA, CPI) are emitted as model inputs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from wpd_transformer.config import FeatureConfig, WaveletConfig
from wpd_transformer.wavelets import compute_wavelet_energy_ratios, decompose_features

EPS = 1e-8

# Asset-specific channels passed through causal MODWPT (multi-frequency decomposition)
WAVELET_CHANNEL_NAMES: List[str] = [
    "log_ret_1d",
    "overnight_gap",
    "intraday_ret",
    "hl_range",
    "vol_yz_20",
    "vol_ratio_5_20",
    "log_vol_z20",
    "amihud_z20",
    "rsi_14_norm",
    "macd_norm",
    "macd_hist_norm",
    "bb_pct_b",
    "rel_ma20",
    "rel_ma60",
]

# Macro-shared columns (identical across tickers on a given date; never cross-sectionally z-scored)
MACRO_SHARED_COLS: set[str] = {
    "spy_ret_1d",
    "spy_ret_5d",
    "spy_ret_20d",
    "vix_log_chg_1d",
    "vix_level_z60",
    "yield_slope",
    "yield_slope_chg_5d",
    "curve_30_10",
    "tlt_ret_5d",
    "hyg_tlt_ret_5d",
    "qqq_spy_ret_5d",
    "gld_ret_5d",
    "dxy_ret_5d",
    "oil_ret_5d",
    "dow_sin",
    "dow_cos",
    "month_sin",
    "month_cos",
    "fred_dff_chg_5d",
    "fred_t10y2y",
    "fred_unrate_chg",
    "fred_cpi_yoy",
}


@dataclass
class AssetFeatureBundle:
    """Prepared causal feature arrays and aligned forward targets for a single ticker."""

    ticker: str
    sector: str
    dates: pd.DatetimeIndex
    X_bands: np.ndarray            # (T, C_wave, K) float32
    X_context: np.ndarray          # (T, C_ctx) float32
    wave_feature_names: List[str]
    context_feature_names: List[str]
    y_model: np.ndarray            # (T, H) float32 (target used for training/loss)
    y_raw_ret: np.ndarray          # (T, H) float32 simple forward return exp(log_ret)-1
    y_log_ret: np.ndarray          # (T, H) float32 forward log return
    y_excess_ret: np.ndarray       # (T, H) float32 simple forward excess return vs SPY
    next_day_ret: np.ndarray       # (T,) float32 realized simple return from t to t+1
    daily_vol: np.ndarray          # (T,) float32 strictly causal realized daily vol at t
    horizons: List[int]
    raw_df: pd.DataFrame           # compact DataFrame of flat features (for GBDT/Ridge baselines)


def _safe_log(x: pd.Series) -> pd.Series:
    return np.log(x.clip(lower=EPS))


def _wilder_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """Wilder's smoothed RSI normalized to [-1, 1] with safe zero-loss handling."""
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    denom = avg_gain + avg_loss
    rsi = np.where(denom > EPS, 100.0 * avg_gain / np.where(denom > EPS, denom, 1.0), 50.0)
    return pd.Series((rsi - 50.0) / 50.0, index=close.index)


def _rolling_zscore(s: pd.Series, window: int = 20, clip: float = 5.0) -> pd.Series:
    mu = s.rolling(window=window, min_periods=window).mean()
    sd = s.rolling(window=window, min_periods=window).std().replace(0.0, np.nan)
    z = (s - mu) / (sd + EPS)
    return z.clip(-clip, clip)


def _yang_zhang_volatility(df: pd.DataFrame, window: int = 20) -> pd.Series:
    """Strictly causal Yang-Zhang realized daily volatility estimator."""
    log_ho = _safe_log(df["High"] / df["Open"].clip(lower=EPS))
    log_lo = _safe_log(df["Low"] / df["Open"].clip(lower=EPS))
    log_co = _safe_log(df["Close"] / df["Open"].clip(lower=EPS))
    log_oc = _safe_log(df["Open"] / df["Close"].shift(1).clip(lower=EPS))

    rs = (log_ho * (log_ho - log_co) + log_lo * (log_lo - log_co)).rolling(
        window, min_periods=window
    ).mean()
    sigma_o2 = log_oc.rolling(window, min_periods=window).var()
    sigma_c2 = log_co.rolling(window, min_periods=window).var()
    k = 0.34 / (1.34 + (window + 1.0) / max(window - 1.0, 1.0))
    yz_var = (sigma_o2 + k * sigma_c2 + (1.0 - k) * rs).clip(lower=0.0)
    return np.sqrt(yz_var)


def _garman_klass_volatility(df: pd.DataFrame, window: int = 20) -> pd.Series:
    log_hl = _safe_log(df["High"] / df["Low"].clip(lower=EPS))
    log_co = _safe_log(df["Close"] / df["Open"].clip(lower=EPS))
    gk = 0.5 * log_hl**2 - (2.0 * np.log(2.0) - 1.0) * log_co**2
    return np.sqrt(gk.rolling(window, min_periods=window).mean().clip(lower=0.0))


def _parkinson_volatility(df: pd.DataFrame, window: int = 20) -> pd.Series:
    log_hl = _safe_log(df["High"] / df["Low"].clip(lower=EPS))
    factor = 1.0 / (4.0 * np.log(2.0))
    return np.sqrt((factor * log_hl**2).rolling(window, min_periods=window).mean().clip(lower=0.0))


def _compute_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    prev_close = df["Close"].shift(1)
    tr1 = df["High"] - df["Low"]
    tr2 = (df["High"] - prev_close).abs()
    tr3 = (df["Low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()


def _compute_macro_features(
    macro_df: Optional[pd.DataFrame],
    index: pd.DatetimeIndex,
) -> pd.DataFrame:
    """Derive strictly causal stationary macro/cross-asset features aligned to ``index``."""
    out = pd.DataFrame(index=index)
    if macro_df is None or macro_df.empty:
        return out

    # Causal reindex (ffill only, never bfill!)
    union_idx = macro_df.index.union(index).sort_values()
    m = macro_df.reindex(union_idx).ffill().reindex(index)

    if "SPY" in m.columns:
        spy_log = _safe_log(m["SPY"])
        out["spy_ret_1d"] = spy_log.diff(1)
        out["spy_ret_5d"] = spy_log.diff(5)
        out["spy_ret_20d"] = spy_log.diff(20)
    if "QQQ" in m.columns and "SPY" in m.columns:
        out["qqq_spy_ret_5d"] = _safe_log(m["QQQ"]).diff(5) - _safe_log(m["SPY"]).diff(5)
    if "VIX" in m.columns:
        vix_log = _safe_log(m["VIX"])
        out["vix_log_chg_1d"] = vix_log.diff(1)
        out["vix_level_z60"] = _rolling_zscore(vix_log, window=60)
    if "TNX" in m.columns and "IRX" in m.columns:
        slope = m["TNX"] - m["IRX"]
        out["yield_slope"] = slope
        out["yield_slope_chg_5d"] = slope.diff(5)
    if "TYX" in m.columns and "TNX" in m.columns:
        out["curve_30_10"] = m["TYX"] - m["TNX"]
    if "TLT" in m.columns:
        out["tlt_ret_5d"] = _safe_log(m["TLT"]).diff(5)
    if "HYG" in m.columns and "TLT" in m.columns:
        out["hyg_tlt_ret_5d"] = _safe_log(m["HYG"]).diff(5) - _safe_log(m["TLT"]).diff(5)
    if "GLD" in m.columns:
        out["gld_ret_5d"] = _safe_log(m["GLD"]).diff(5)
    if "DXY" in m.columns:
        out["dxy_ret_5d"] = _safe_log(m["DXY"]).diff(5)
    if "OIL" in m.columns:
        out["oil_ret_5d"] = _safe_log(m["OIL"]).diff(5)

    # Optional lag-shifted FRED indicators (stationary transforms only)
    if "Fed_Funds_Rate" in m.columns:
        out["fred_dff_chg_5d"] = m["Fed_Funds_Rate"].diff(5)
    if "Yield_Curve_10Y2Y" in m.columns:
        out["fred_t10y2y"] = m["Yield_Curve_10Y2Y"]
    if "Unemployment_Rate" in m.columns:
        out["fred_unrate_chg"] = m["Unemployment_Rate"].diff(21)
    if "CPI" in m.columns:
        out["fred_cpi_yoy"] = m["CPI"].pct_change(252)

    return out


def compute_asset_features(
    ticker: str,
    ohlcv: pd.DataFrame,
    macro_df: Optional[pd.DataFrame],
    feature_cfg: FeatureConfig,
    wavelet_cfg: WaveletConfig,
    sector: str = "Unknown",
    include_targets: bool = True,
    sector_etf_close: Optional[pd.Series] = None,
    earnings_dates: Optional[pd.DatetimeIndex] = None,
    sec_fundamentals: Optional[pd.DataFrame] = None,
) -> Optional[AssetFeatureBundle]:
    """Build strictly causal wavelet-decomposed features, context features, and targets.

    Returns None if insufficient valid history remains after causal warmup and target shift.
    """
    df = ohlcv.copy().sort_index()
    if df.empty or len(df) < 120:
        return None
    for col in ["Open", "High", "Low", "Close", "Volume"]:
        if col not in df.columns:
            raise ValueError(f"Missing OHLCV column '{col}' for {ticker}")

    close = df["Close"].astype(float)
    open_px = df["Open"].astype(float).where(df["Open"] > 0, close)
    high = df["High"].astype(float).where(df["High"] > 0, close)
    low = df["Low"].astype(float).where(df["Low"] > 0, close)
    volume = df["Volume"].astype(float).fillna(0.0).clip(lower=0.0)
    clean_ohlcv = pd.DataFrame(
        {"Open": open_px, "High": high, "Low": low, "Close": close, "Volume": volume},
        index=df.index,
    )

    log_c = _safe_log(close)
    log_ret_1d = log_c.diff(1)
    overnight_gap = _safe_log(open_px / close.shift(1).clip(lower=EPS))
    intraday_ret = _safe_log(close / open_px.clip(lower=EPS))
    hl_range = _safe_log(high / low.clip(lower=EPS))

    vol_w = feature_cfg.vol_window
    vol_yz = _yang_zhang_volatility(clean_ohlcv, window=vol_w)
    vol_gk = _garman_klass_volatility(clean_ohlcv, window=vol_w)
    vol_park = _parkinson_volatility(clean_ohlcv, window=vol_w)
    vol_5 = log_ret_1d.rolling(5, min_periods=5).std()
    vol_20 = log_ret_1d.rolling(vol_w, min_periods=vol_w).std()
    vol_ratio = (vol_5 / (vol_20 + EPS) - 1.0).clip(-3.0, 5.0)

    # Liquidity & volume dynamics
    log_vol = np.log1p(volume)
    log_vol_z20 = _rolling_zscore(log_vol, window=20)
    dollar_vol = (close * volume).clip(lower=1.0)
    amihud = np.log1p(log_ret_1d.abs() * 1e6 / dollar_vol)
    amihud_z20 = _rolling_zscore(amihud, window=20)
    vol_ma20 = volume.rolling(20, min_periods=20).mean()
    vol_surge = np.log1p((volume / (vol_ma20 + EPS)).clip(lower=0.0, upper=20.0))

    obv_dir = np.sign(log_ret_1d).fillna(0.0)
    obv = (obv_dir * volume).cumsum()
    obv_roc_10 = (obv.diff(10) / (vol_ma20 * 10.0 + EPS)).clip(-5.0, 5.0)

    # Momentum / oscillators (all scale-invariant)
    atr14 = _compute_atr(clean_ohlcv, period=14)
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    macd_sig = macd.ewm(span=9, adjust=False).mean()
    macd_norm = (macd / (atr14 + EPS)).clip(-5.0, 5.0)
    macd_hist_norm = ((macd - macd_sig) / (atr14 + EPS)).clip(-5.0, 5.0)
    rsi_norm = _wilder_rsi(close, period=14)

    ma20 = close.rolling(20, min_periods=20).mean()
    ma60 = close.rolling(60, min_periods=60).mean()
    bb_std = close.rolling(20, min_periods=20).std()
    bb_upper = ma20 + 2.0 * bb_std
    bb_lower = ma20 - 2.0 * bb_std
    bb_pct_b = ((close - bb_lower) / ((bb_upper - bb_lower) + EPS) - 0.5).clip(-2.0, 2.0)
    bb_width = ((bb_upper - bb_lower) / (ma20 + EPS)).clip(0.0, 2.0)
    rel_ma20 = _safe_log(close / ma20.clip(lower=EPS))
    rel_ma60 = _safe_log(close / ma60.clip(lower=EPS))
    atr_pct = (atr14 / (close + EPS)).clip(0.0, 1.0)
    close_loc_val = ((close - low) / ((high - low) + EPS) - 0.5).clip(-0.5, 0.5)

    # Regime / distribution / longer-term momentum
    skew_20 = log_ret_1d.rolling(20, min_periods=20).skew().clip(-5.0, 5.0)
    autocorr_20 = log_ret_1d.rolling(20, min_periods=20).corr(log_ret_1d.shift(1)).clip(-1.0, 1.0)
    # 52w high using min_periods=60 so shorter synthetic datasets work causally too
    roll_max_252 = close.rolling(252, min_periods=60).max()
    dist_52w_high = _safe_log(close / roll_max_252.clip(lower=EPS))

    # Core macro & cross-asset features (strictly causal)
    macro_feat = _compute_macro_features(macro_df, df.index)

    # Build wavelet input matrix (stationary core signals)
    wave_df = pd.DataFrame(
        {
            "log_ret_1d": log_ret_1d,
            "overnight_gap": overnight_gap,
            "intraday_ret": intraday_ret,
            "hl_range": hl_range,
            "vol_yz_20": vol_yz,
            "vol_ratio_5_20": vol_ratio,
            "log_vol_z20": log_vol_z20,
            "amihud_z20": amihud_z20,
            "rsi_14_norm": rsi_norm,
            "macd_norm": macd_norm,
            "macd_hist_norm": macd_hist_norm,
            "bb_pct_b": bb_pct_b,
            "rel_ma20": rel_ma20,
            "rel_ma60": rel_ma60,
        },
        index=df.index,
    )

    if "spy_ret_1d" in macro_feat.columns:
        wave_df["excess_ret_1d"] = log_ret_1d - macro_feat["spy_ret_1d"]
    if "vix_log_chg_1d" in macro_feat.columns:
        wave_df["vix_log_chg_1d"] = macro_feat["vix_log_chg_1d"]

    # Build non-wavelet context matrix
    ctx_df = pd.DataFrame(
        {
            "log_ret_5d": log_c.diff(5),
            "log_ret_20d": log_c.diff(20),
            "log_ret_60d": log_c.diff(60),
            "vol_gk_20": vol_gk,
            "vol_park_20": vol_park,
            "skew_20": skew_20,
            "autocorr_20": autocorr_20,
            "close_loc_val": close_loc_val,
            "obv_roc_10": obv_roc_10,
            "vol_surge": vol_surge,
            "bb_width": bb_width,
            "atr_pct": atr_pct,
            "dist_52w_high": dist_52w_high,
        },
        index=df.index,
    )

    if "spy_ret_1d" in macro_feat.columns:
        spy_r1 = macro_feat["spy_ret_1d"]
        cov_60 = log_ret_1d.rolling(60, min_periods=40).cov(spy_r1)
        var_60 = spy_r1.rolling(60, min_periods=40).var().replace(0.0, np.nan)
        ctx_df["beta_60"] = (cov_60 / (var_60 + EPS)).clip(-2.0, 4.0)
        ctx_df["excess_ret_5d"] = log_c.diff(5) - macro_feat["spy_ret_5d"]
        ctx_df["excess_ret_20d"] = log_c.diff(20) - macro_feat["spy_ret_20d"]

    for col in macro_feat.columns:
        ctx_df[col] = macro_feat[col]

    # Sector ETF relative features (strictly causal)
    sec_log_series: Optional[pd.Series] = None
    if sector_etf_close is not None and not sector_etf_close.empty:
        union_s = sector_etf_close.index.union(df.index).sort_values()
        sec_aligned = sector_etf_close.reindex(union_s).ffill().reindex(df.index)
        sec_log_series = _safe_log(sec_aligned)
        sec_r1 = sec_log_series.diff(1)
        sec_r5 = sec_log_series.diff(5)
        sec_r20 = sec_log_series.diff(20)
        ctx_df["sector_ret_1d"] = sec_r1
        ctx_df["sector_ret_5d"] = sec_r5
        ctx_df["stock_minus_sector_1d"] = log_ret_1d - sec_r1
        ctx_df["stock_minus_sector_5d"] = log_c.diff(5) - sec_r5
        ctx_df["stock_minus_sector_20d"] = log_c.diff(20) - sec_r20
        if "spy_ret_5d" in macro_feat.columns:
            ctx_df["sector_rel_spy_5d"] = sec_r5 - macro_feat["spy_ret_5d"]

    # Optional strictly past earnings-announcement proximity (never uses future scheduled dates!)
    if earnings_dates is not None and len(earnings_dates) > 0:
        ed_vals = pd.DatetimeIndex(sorted(earnings_dates.normalize().unique())).to_numpy(dtype="datetime64[D]")
        t_vals = df.index.normalize().to_numpy(dtype="datetime64[D]")
        # Index of last earnings date <= date t
        pos_e = np.searchsorted(ed_vals, t_vals, side="right") - 1
        days_since = np.where(pos_e >= 0, (t_vals - ed_vals[np.maximum(pos_e, 0)]).astype(np.float64), 90.0)
        days_since = np.clip(days_since, 0.0, 120.0)
        ctx_df["days_since_earnings_norm"] = days_since / 90.0
        ctx_df["earnings_post_5d"] = (days_since <= 5.0).astype(np.float64)

    # Optional SEC EDGAR filing-date-aligned fundamentals (causal ffill only!)
    if sec_fundamentals is not None and not sec_fundamentals.empty:
        union_f = sec_fundamentals.index.union(df.index).sort_values()
        f_aligned = sec_fundamentals.reindex(union_f).ffill().reindex(df.index)
        for col in f_aligned.columns:
            ctx_df[col] = f_aligned[col].fillna(0.0)

    # Cyclical calendar features (deterministic, known at t)
    dow = df.index.dayofweek.to_numpy(dtype=np.float64)
    month = (df.index.month - 1).to_numpy(dtype=np.float64)
    ctx_df["dow_sin"] = np.sin(2.0 * np.pi * dow / 5.0)
    ctx_df["dow_cos"] = np.cos(2.0 * np.pi * dow / 5.0)
    ctx_df["month_sin"] = np.sin(2.0 * np.pi * month / 12.0)
    ctx_df["month_cos"] = np.cos(2.0 * np.pi * month / 12.0)

    # Strictly causal Wavelet Packet Decomposition
    # Replace infinities before decomposition (strictly causal row-wise)
    wave_df = wave_df.replace([np.inf, -np.inf], np.nan)
    ctx_df = ctx_df.replace([np.inf, -np.inf], np.nan)

    # Wait until every wavelet channel has started before running MODWPT so columns share aligned history
    wave_vals = wave_df.to_numpy(dtype=np.float64)
    bands_3d = decompose_features(
        wave_vals,
        wavelet=wavelet_cfg.wavelet,
        level=wavelet_cfg.level,
        method=wavelet_cfg.method,
        rolling_window=wavelet_cfg.rolling_window,
        enabled=wavelet_cfg.enabled,
    )  # (T, C_wave, K)

    # Add causal wavelet packet energy ratios for log_ret_1d (channel 0) as regime context
    if wavelet_cfg.enabled and bands_3d.shape[2] > 1:
        energy_ratios = compute_wavelet_energy_ratios(bands_3d[:, 0, :], window=20)
        for b_idx in range(energy_ratios.shape[1]):
            ctx_df[f"wpd_energy_r_{b_idx}"] = energy_ratios[:, b_idx]

    # Build aligned multi-horizon forward targets (ZERO gap bug: close_t -> close_{t+h})
    horizons = list(feature_cfg.horizons)
    n_rows = len(df)
    n_h = len(horizons)
    daily_vol = vol_20.bfill().clip(lower=0.002) if False else vol_20.clip(lower=0.002)  # strictly causal

    y_log_ret = np.full((n_rows, n_h), np.nan, dtype=np.float64)
    y_raw_ret = np.full((n_rows, n_h), np.nan, dtype=np.float64)
    y_excess_ret = np.full((n_rows, n_h), np.nan, dtype=np.float64)
    y_model = np.full((n_rows, n_h), np.nan, dtype=np.float64)

    spy_log_series: Optional[pd.Series] = None
    if macro_df is not None and "SPY" in macro_df.columns:
        union_idx = macro_df.index.union(df.index).sort_values()
        spy_aligned = macro_df["SPY"].reindex(union_idx).ffill().reindex(df.index)
        spy_log_series = _safe_log(spy_aligned)

    if include_targets:
        dv = daily_vol.to_numpy(dtype=np.float64)
        for h_idx, h in enumerate(horizons):
            fwd_log = (log_c.shift(-h) - log_c).to_numpy(dtype=np.float64)
            fwd_simple = np.expm1(fwd_log)
            if spy_log_series is not None:
                mkt_log = (spy_log_series.shift(-h) - spy_log_series).to_numpy(dtype=np.float64)
                mkt_simple = np.expm1(mkt_log)
            else:
                mkt_log = np.zeros_like(fwd_log)
                mkt_simple = np.zeros_like(fwd_simple)

            y_log_ret[:, h_idx] = fwd_log
            y_raw_ret[:, h_idx] = fwd_simple
            y_excess_ret[:, h_idx] = fwd_simple - mkt_simple

            vol_h = dv * np.sqrt(float(h))
            tt = feature_cfg.target_type
            if tt == "raw":
                y_model[:, h_idx] = fwd_log
            elif tt == "excess":
                y_model[:, h_idx] = fwd_log - mkt_log
            elif tt == "vol_norm":
                y_model[:, h_idx] = fwd_log / np.where(np.isfinite(vol_h), vol_h, np.nan)
            elif tt == "excess_vol_norm":
                y_model[:, h_idx] = (fwd_log - mkt_log) / np.where(np.isfinite(vol_h), vol_h, np.nan)
            elif tt == "sector_excess_vol_norm":
                if sec_log_series is not None:
                    sec_fwd = (sec_log_series.shift(-h) - sec_log_series).to_numpy(dtype=np.float64)
                else:
                    sec_fwd = mkt_log
                y_model[:, h_idx] = (fwd_log - sec_fwd) / np.where(np.isfinite(vol_h), vol_h, np.nan)
            else:
                raise ValueError(f"Unknown target_type: {tt}")

    next_day_ret = np.expm1(log_ret_1d.shift(-1).to_numpy(dtype=np.float64))

    # Build valid mask: all wavelet bands, context features, daily_vol, and targets (if needed) finite
    valid_bands = np.all(np.isfinite(bands_3d), axis=(1, 2))
    valid_ctx = np.all(np.isfinite(ctx_df.to_numpy(dtype=np.float64)), axis=1)
    valid_vol = np.isfinite(daily_vol.to_numpy(dtype=np.float64))
    valid_mask = valid_bands & valid_ctx & valid_vol
    if include_targets:
        valid_tgt = np.all(np.isfinite(y_model), axis=1) & np.isfinite(next_day_ret)
        valid_mask = valid_mask & valid_tgt

    idx = np.flatnonzero(valid_mask)
    if idx.size < 30:
        return None

    # Compact flat tabular DataFrame for GBDT & Ridge baselines (strictly causal)
    flat_dict: Dict[str, np.ndarray] = {}
    wave_names = list(wave_df.columns)
    k_bands = bands_3d.shape[2]
    for c_idx, cname in enumerate(wave_names):
        if k_bands == 1:
            flat_dict[cname] = bands_3d[idx, c_idx, 0]
        else:
            for b_idx in range(k_bands):
                flat_dict[f"{cname}__b{b_idx}"] = bands_3d[idx, c_idx, b_idx]
    for cname in ctx_df.columns:
        flat_dict[cname] = ctx_df[cname].to_numpy(dtype=np.float64)[idx]
    # Include short causal lags of key return/wavelet features so tabular baselines remain fair
    for cname in ["log_ret_1d", "excess_ret_1d", "rsi_14_norm", "macd_hist_norm"]:
        if cname in wave_df.columns:
            ser = wave_df[cname]
            for lag in (1, 2, 5, 10):
                flat_dict[f"{cname}_lag{lag}"] = ser.shift(lag).to_numpy(dtype=np.float64)[idx]

    flat_df = pd.DataFrame(flat_dict, index=df.index[idx]).astype(np.float32)

    return AssetFeatureBundle(
        ticker=ticker,
        sector=sector,
        dates=df.index[idx],
        X_bands=bands_3d[idx].astype(np.float32),
        X_context=ctx_df.to_numpy(dtype=np.float32)[idx],
        wave_feature_names=wave_names,
        context_feature_names=list(ctx_df.columns),
        y_model=y_model[idx].astype(np.float32),
        y_raw_ret=y_raw_ret[idx].astype(np.float32),
        y_log_ret=y_log_ret[idx].astype(np.float32),
        y_excess_ret=y_excess_ret[idx].astype(np.float32),
        next_day_ret=next_day_ret[idx].astype(np.float32),
        daily_vol=daily_vol.to_numpy(dtype=np.float32)[idx],
        horizons=horizons,
        raw_df=flat_df,
    )


def apply_cross_sectional_zscore(
    bundles: Dict[str, AssetFeatureBundle],
    clip: float = 5.0,
) -> Dict[str, AssetFeatureBundle]:
    """Cross-sectionally z-score asset-specific features per date across tickers.

    Strictly leak-free: on any date t, only tickers trading on date t contribute.
    Macro-shared columns (identical across all tickers on date t) are preserved untouched.
    """
    if len(bundles) < 3:
        return bundles

    wave_names = next(iter(bundles.values())).wave_feature_names
    ctx_names = next(iter(bundles.values())).context_feature_names
    asset_wave_idx = [i for i, n in enumerate(wave_names) if n not in MACRO_SHARED_COLS]
    asset_ctx_idx = [i for i, n in enumerate(ctx_names) if n not in MACRO_SHARED_COLS]

    # Collect per-date feature slices via fast pandas groupby on flattened arrays
    # Wavelet bands: (N_total, C_asset * K)
    date_list, ticker_list, row_list = [], [], []
    wave_mats, ctx_mats = [], []
    for ticker, b in bundles.items():
        n = len(b.dates)
        date_list.append(b.dates.to_numpy())
        ticker_list.append(np.full(n, ticker, dtype=object))
        row_list.append(np.arange(n, dtype=np.int64))
        wave_mats.append(b.X_bands[:, asset_wave_idx, :].reshape(n, -1))
        ctx_mats.append(b.X_context[:, asset_ctx_idx])

    all_dates = np.concatenate(date_list)
    all_tickers = np.concatenate(ticker_list)
    all_rows = np.concatenate(row_list)
    all_wave = np.concatenate(wave_mats, axis=0).astype(np.float64)
    all_ctx = np.concatenate(ctx_mats, axis=0).astype(np.float64)

    def _cs_zscore(mat: np.ndarray, dates: np.ndarray) -> np.ndarray:
        df = pd.DataFrame(mat)
        grp = df.groupby(dates, sort=False)
        mu = grp.transform("mean")
        sd = grp.transform("std").replace(0.0, np.nan)
        z = ((df - mu) / (sd + EPS)).fillna(0.0).clip(-clip, clip)
        return z.to_numpy(dtype=np.float32)

    z_wave = _cs_zscore(all_wave, all_dates)
    z_ctx = _cs_zscore(all_ctx, all_dates)

    # Also cross-sectionally z-score asset-specific raw_df columns for fair baseline comparisons
    raw_frames = []
    for ticker, b in bundles.items():
        rf = b.raw_df.copy()
        rf["__ticker__"] = ticker
        raw_frames.append(rf)
    raw_all = pd.concat(raw_frames, axis=0)
    raw_tickers = raw_all.pop("__ticker__").to_numpy()
    raw_dates = raw_all.index.to_numpy()
    raw_asset_cols = [
        c for c in raw_all.columns
        if c not in MACRO_SHARED_COLS and c.split("__b")[0].split("_lag")[0] not in MACRO_SHARED_COLS
    ]
    if raw_asset_cols:
        grp_raw = raw_all[raw_asset_cols].groupby(raw_dates, sort=False)
        mu_r = grp_raw.transform("mean")
        sd_r = grp_raw.transform("std").replace(0.0, np.nan)
        raw_all[raw_asset_cols] = ((raw_all[raw_asset_cols] - mu_r) / (sd_r + EPS)).fillna(0.0).clip(-clip, clip)

    # Scatter back into copied bundles
    k_bands = next(iter(bundles.values())).X_bands.shape[2]
    new_bundles: Dict[str, AssetFeatureBundle] = {}
    cursor = 0
    for ticker, b in bundles.items():
        n = len(b.dates)
        xb = b.X_bands.copy()
        xc = b.X_context.copy()
        xb[:, asset_wave_idx, :] = z_wave[cursor : cursor + n].reshape(n, len(asset_wave_idx), k_bands)
        xc[:, asset_ctx_idx] = z_ctx[cursor : cursor + n]
        cursor += n

        t_mask = raw_tickers == ticker
        rf_new = raw_all.iloc[np.flatnonzero(t_mask)].astype(np.float32)

        new_bundles[ticker] = AssetFeatureBundle(
            ticker=b.ticker,
            sector=b.sector,
            dates=b.dates,
            X_bands=xb,
            X_context=xc,
            wave_feature_names=b.wave_feature_names,
            context_feature_names=b.context_feature_names,
            y_model=b.y_model,
            y_raw_ret=b.y_raw_ret,
            y_log_ret=b.y_log_ret,
            y_excess_ret=b.y_excess_ret,
            next_day_ret=b.next_day_ret,
            daily_vol=b.daily_vol,
            horizons=b.horizons,
            raw_df=rf_new,
        )

    _ = (all_tickers, all_rows)
    return new_bundles
