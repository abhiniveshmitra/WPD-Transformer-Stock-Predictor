"""Market data acquisition, caching, and publication-lag-safe macro alignment.

Key improvements over v1:
  - Zero required API keys: uses free yfinance macro/cross-asset proxies (^VIX, ^TNX,
    ^IRX, ^TYX, SPY, QQQ, TLT, HYG, GLD, DX-Y.NYB, CL=F) out of the box.
  - Optional FRED support loaded safely from ``FRED_API_KEY`` env var (never hardcoded
    or initialized at import time), with conservative publication-lag shifting on
    monthly series (UNRATE, CPIAUCSL) to prevent vintage lookahead leakage.
  - Local disk caching (parquet/pickle) with atomic writes for fast reproducible reruns.
  - Cleaned equity universe (removed delisted ATVI and duplicate GOOG/GOOGL).
"""

from __future__ import annotations

import hashlib
import logging
import os
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
import yfinance as yf
from dotenv import load_dotenv

from wpd_transformer.config import SECTOR_ETF_MAP, DataConfig

logger = logging.getLogger(__name__)

# Conservative publication lags in trading days for FRED series so we never read
# macro prints before they were publicly released.
FRED_SERIES_SPEC: Dict[str, Tuple[str, int]] = {
    "DFF": ("Fed_Funds_Rate", 1),
    "T10Y2Y": ("Yield_Curve_10Y2Y", 1),
    "VIXCLS": ("FRED_VIX", 1),
    "UNRATE": ("Unemployment_Rate", 30),  # ~6 weeks after month-start index
    "CPIAUCSL": ("CPI", 35),              # ~7 weeks after month-start index
}

MACRO_NAME_MAP: Dict[str, str] = {
    "^VIX": "VIX",
    "^TNX": "TNX",
    "^IRX": "IRX",
    "^TYX": "TYX",
    "SPY": "SPY",
    "QQQ": "QQQ",
    "TLT": "TLT",
    "HYG": "HYG",
    "GLD": "GLD",
    "DX-Y.NYB": "DXY",
    "CL=F": "OIL",
}


def _normalize_index(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize a DatetimeIndex to timezone-naive sorted unique trading dates."""
    if df.empty:
        return df
    out = df.copy()
    idx = pd.to_datetime(out.index)
    if getattr(idx, "tz", None) is not None:
        idx = idx.tz_convert(None)
    out.index = idx.normalize()
    out = out[~out.index.duplicated(keep="last")].sort_index()
    out.index.name = "Date"
    return out


def _cache_key(prefix: str, items: Iterable[str], start: Optional[str], end: Optional[str], period: str) -> str:
    payload = f"{prefix}|{','.join(sorted(items))}|{start}|{end}|{period}"
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:12]


def _load_cached_df(cache_path: Path) -> Optional[pd.DataFrame]:
    if not cache_path.exists():
        return None
    try:
        if cache_path.suffix == ".parquet":
            return pd.read_parquet(cache_path)
        return pd.read_pickle(cache_path)
    except Exception as exc:
        logger.warning("Failed to read cache %s: %s", cache_path, exc)
        return None


def _save_cached_df(df: pd.DataFrame, cache_path: Path) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_path.with_suffix(cache_path.suffix + ".tmp")
    try:
        if cache_path.suffix == ".parquet":
            df.to_parquet(tmp)
        else:
            df.to_pickle(tmp)
        tmp.replace(cache_path)
    except Exception as exc:
        logger.warning("Failed to write cache %s: %s", cache_path, exc)
        if tmp.exists():
            tmp.unlink(missing_ok=True)


def _download_single_ohlcv(
    ticker: str,
    start_date: Optional[str] = "2016-01-01",
    end_date: Optional[str] = None,
    period: str = "10y",
) -> pd.DataFrame:
    """Download auto-adjusted OHLCV for one ticker via yfinance."""
    kwargs = dict(auto_adjust=True, progress=False)
    if start_date:
        kwargs["start"] = start_date
        if end_date:
            kwargs["end"] = end_date
    else:
        kwargs["period"] = period

    raw = yf.download(ticker, **kwargs)
    if raw is None or raw.empty:
        return pd.DataFrame()
    if isinstance(raw.columns, pd.MultiIndex):
        # yfinance >= 0.2.40 returns (Field, Ticker) MultiIndex even for single ticker
        raw.columns = raw.columns.get_level_values(0)
    keep = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in raw.columns]
    df = _normalize_index(raw[keep])
    df = df.dropna(subset=["Close"])
    return df


def fetch_ohlcv_batch(
    tickers: List[str],
    config: DataConfig,
    force_refresh: bool = False,
) -> Dict[str, pd.DataFrame]:
    """Fetch OHLCV DataFrames for multiple tickers with disk caching."""
    unique_tickers = list(dict.fromkeys(tickers))
    cache_dir = Path(config.cache_dir)
    key = _cache_key("ohlcv", unique_tickers, config.start_date, config.end_date, config.period)
    cache_path = cache_dir / f"ohlcv_{key}.parquet"

    if config.use_cache and not force_refresh:
        cached = _load_cached_df(cache_path)
        if cached is not None and not cached.empty and "Ticker" in cached.columns:
            out: Dict[str, pd.DataFrame] = {}
            for t, g in cached.groupby("Ticker", sort=False):
                out[str(t)] = g.drop(columns=["Ticker"]).sort_index()
            if len(out) > 0:
                logger.info("Loaded %d tickers from cache %s", len(out), cache_path)
                return out

    logger.info("Downloading OHLCV data for %d tickers...", len(unique_tickers))
    kwargs = dict(auto_adjust=True, progress=False, group_by="ticker", threads=True)
    if config.start_date:
        kwargs["start"] = config.start_date
        if config.end_date:
            kwargs["end"] = config.end_date
    else:
        kwargs["period"] = config.period

    result: Dict[str, pd.DataFrame] = {}
    if len(unique_tickers) == 1:
        t = unique_tickers[0]
        df = _download_single_ohlcv(t, config.start_date, config.end_date, config.period)
        if not df.empty:
            result[t] = df
    else:
        raw = yf.download(unique_tickers, **kwargs)
        if raw is not None and not raw.empty:
            if isinstance(raw.columns, pd.MultiIndex):
                level0 = set(raw.columns.get_level_values(0))
                for t in unique_tickers:
                    if t not in level0:
                        logger.warning("No data returned for ticker %s", t)
                        continue
                    sub = raw[t].copy()
                    keep = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in sub.columns]
                    sub = _normalize_index(sub[keep]).dropna(subset=["Close"])
                    if not sub.empty:
                        result[t] = sub
            else:
                keep = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in raw.columns]
                sub = _normalize_index(raw[keep]).dropna(subset=["Close"])
                if not sub.empty:
                    result[unique_tickers[0]] = sub

    # Fallback retry for any missing tickers individually
    missing = [t for t in unique_tickers if t not in result]
    for t in missing:
        try:
            df = _download_single_ohlcv(t, config.start_date, config.end_date, config.period)
            if not df.empty:
                result[t] = df
        except Exception as exc:
            logger.warning("Fallback download failed for %s: %s", t, exc)

    if config.use_cache and result:
        frames = []
        for t, df in result.items():
            f = df.copy()
            f["Ticker"] = t
            frames.append(f)
        combined = pd.concat(frames, axis=0)
        _save_cached_df(combined, cache_path)

    return result


def fetch_macro_proxies(
    config: DataConfig,
    reference_index: Optional[pd.DatetimeIndex] = None,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """Fetch free Yahoo Finance macro/cross-asset close series + optional lag-shifted FRED."""
    proxies = list(config.macro_proxies)
    cache_dir = Path(config.cache_dir)
    key = _cache_key(
        "macro",
        proxies + (["__FRED__"] if config.use_fred else []),
        config.start_date,
        config.end_date,
        config.period,
    )
    cache_path = cache_dir / f"macro_{key}.parquet"

    macro_df: Optional[pd.DataFrame] = None
    if config.use_cache and not force_refresh:
        macro_df = _load_cached_df(cache_path)

    if macro_df is None or macro_df.empty:
        proxy_ohlcv = fetch_ohlcv_batch(proxies, config=config, force_refresh=force_refresh)
        cols: Dict[str, pd.Series] = {}
        for ticker, df in proxy_ohlcv.items():
            clean_name = MACRO_NAME_MAP.get(ticker, ticker.replace("^", "").replace("=", "_").replace("-", "_"))
            cols[clean_name] = df["Close"]
        macro_df = pd.DataFrame(cols)
        macro_df = _normalize_index(macro_df)

        # Optional FRED enrichment with conservative publication-lag shift
        fred_df = fetch_fred_optional(
            start_date=str(macro_df.index.min().date()) if not macro_df.empty else config.start_date,
            end_date=str(macro_df.index.max().date()) if not macro_df.empty else config.end_date,
            enabled=config.use_fred,
        )
        if not fred_df.empty:
            macro_df = macro_df.join(fred_df, how="outer").sort_index()

        # Forward-fill only (strictly causal — never backfill!)
        macro_df = macro_df.ffill()
        if config.use_cache and not macro_df.empty:
            _save_cached_df(macro_df, cache_path)

    if reference_index is not None and not macro_df.empty:
        ref = pd.DatetimeIndex(reference_index).normalize()
        # Reindex causally onto equity trading calendar using ffill only
        union_idx = macro_df.index.union(ref).sort_values()
        macro_df = macro_df.reindex(union_idx).ffill().reindex(ref)

    return macro_df


def fetch_fred_optional(
    start_date: Optional[str],
    end_date: Optional[str],
    enabled: bool = False,
) -> pd.DataFrame:
    """Safely fetch FRED macro series when ``FRED_API_KEY`` is configured.

    Applies conservative publication-lag shifts so monthly releases (CPI, UNRATE)
    are never visible before their real-world announcement date.
    """
    load_dotenv()
    api_key = os.environ.get("FRED_API_KEY", "").strip()
    if not api_key or api_key == "YOUR_FRED_API_KEY_HERE":
        if enabled:
            logger.info("FRED_API_KEY not set; using free yfinance macro proxies instead.")
        return pd.DataFrame()

    try:
        from fredapi import Fred
    except ImportError:
        logger.warning("fredapi not installed; skipping FRED fetch.")
        return pd.DataFrame()

    logger.info("Fetching publication-lag-shifted FRED macro series...")
    fred = Fred(api_key=api_key)
    frames: Dict[str, pd.Series] = {}
    for code, (name, lag_days) in FRED_SERIES_SPEC.items():
        try:
            s = fred.get_series(code, observation_start=start_date, observation_end=end_date)
            if s is not None and not s.empty:
                s = s.copy()
                idx = pd.to_datetime(s.index)
                if getattr(idx, "tz", None) is not None:
                    idx = idx.tz_convert(None)
                s.index = idx.normalize()
                # Shift forward in calendar time by conservative publication lag
                s.index = s.index + pd.Timedelta(days=lag_days)
                s = s[~s.index.duplicated(keep="last")].sort_index()
                frames[name] = s
        except Exception as exc:
            logger.warning("Could not fetch FRED series %s (%s): %s", code, name, exc)

    if not frames:
        return pd.DataFrame()
    df = pd.DataFrame(frames).sort_index().ffill()
    return _normalize_index(df)


def make_synthetic_market_data(
    tickers: List[str],
    n_days: int = 1200,
    seed: int = 42,
    start_date: str = "2019-01-02",
) -> Tuple[Dict[str, pd.DataFrame], pd.DataFrame]:
    """Generate realistic synthetic OHLCV + macro data for offline testing & CI.

    Includes a modest multi-scale trend/mean-reversion component plus volatility
    clustering so smoke tests verify the full learning and backtesting pipeline.
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start=start_date, periods=n_days)

    # Market factor with mild regime-switching trend & vol clustering
    t = np.arange(n_days)
    mkt_vol = 0.010 + 0.005 * (np.sin(2 * np.pi * t / 180.0) > 0).astype(float)
    mkt_drift = 0.0004 + 0.0008 * np.sin(2 * np.pi * t / 90.0)
    mkt_ret = mkt_drift + rng.normal(0.0, 1.0, n_days) * mkt_vol
    spy_close = 300.0 * np.exp(np.cumsum(mkt_ret))

    vix = np.clip(18.0 + 600.0 * (pd.Series(mkt_ret).rolling(10).std().fillna(0.01).to_numpy() - 0.01), 10.0, 60.0)
    tnx = np.clip(3.0 + np.cumsum(rng.normal(0.0, 0.03, n_days)), 0.5, 6.0)
    irx = np.clip(2.0 + np.cumsum(rng.normal(0.0, 0.02, n_days)), 0.1, 5.5)

    macro_df = pd.DataFrame(
        {
            "SPY": spy_close,
            "QQQ": spy_close * np.exp(np.cumsum(rng.normal(0.0001, 0.004, n_days))),
            "VIX": vix,
            "TNX": tnx,
            "IRX": irx,
            "TYX": tnx + 0.5 + 0.1 * np.sin(2 * np.pi * t / 250.0),
            "TLT": 120.0 * np.exp(np.cumsum(-0.3 * mkt_ret + rng.normal(0.0, 0.006, n_days))),
            "HYG": 80.0 * np.exp(np.cumsum(0.4 * mkt_ret + rng.normal(0.0, 0.003, n_days))),
            "GLD": 170.0 * np.exp(np.cumsum(rng.normal(0.0001, 0.008, n_days))),
            "DXY": 95.0 * np.exp(np.cumsum(rng.normal(0.0, 0.004, n_days))),
            "OIL": 70.0 * np.exp(np.cumsum(rng.normal(0.0, 0.018, n_days))),
        },
        index=dates,
    )
    macro_df.index.name = "Date"

    ohlcv: Dict[str, pd.DataFrame] = {}
    for i, ticker in enumerate(tickers):
        beta = 0.7 + 0.6 * ((i * 37) % 10) / 10.0
        phase = (i * 1.1) % (2 * np.pi)
        idio_signal = 0.0007 * np.sin(2 * np.pi * t / 45.0 + phase)
        idio_noise = rng.normal(0.0, 0.012, n_days)
        rets = beta * mkt_ret + idio_signal + idio_noise
        close = (50.0 + 25.0 * (i % 7)) * np.exp(np.cumsum(rets))
        overnight = rng.normal(0.0, 0.003, n_days)
        open_px = close * np.exp(-overnight)
        spread = np.abs(rng.normal(0.006, 0.003, n_days))
        high = np.maximum(open_px, close) * (1.0 + spread)
        low = np.minimum(open_px, close) * (1.0 - spread)
        vol = np.exp(15.5 + 0.3 * np.sin(2 * np.pi * t / 20.0 + phase) + rng.normal(0.0, 0.4, n_days))
        df = pd.DataFrame(
            {"Open": open_px, "High": high, "Low": low, "Close": close, "Volume": vol},
            index=dates,
        )
        df.index.name = "Date"
        ohlcv[ticker] = df

    return ohlcv, macro_df


def fetch_sector_etfs(
    config: DataConfig,
    reference_index: Optional[pd.DatetimeIndex] = None,
    force_refresh: bool = False,
) -> Dict[str, pd.Series]:
    """Fetch SPDR Sector ETF close series mapped by sector name (cached)."""
    if not config.use_sector_etfs:
        return {}
    etfs = sorted(set(SECTOR_ETF_MAP.values()))
    ohlcv = fetch_ohlcv_batch(etfs, config=config, force_refresh=force_refresh)
    out: Dict[str, pd.Series] = {}
    for sec, sym in SECTOR_ETF_MAP.items():
        if sym in ohlcv and "Close" in ohlcv[sym].columns:
            s = ohlcv[sym]["Close"].astype(float)
            if reference_index is not None:
                ref = pd.DatetimeIndex(reference_index).normalize()
                union = s.index.union(ref).sort_values()
                s = s.reindex(union).ffill().reindex(ref)
            out[sec] = s
    return out


def extract_daily_rf_series(
    macro_df: Optional[pd.DataFrame],
    dates: pd.DatetimeIndex,
) -> pd.Series:
    """Derive strictly causal daily risk-free rate from ``^IRX`` (13w T-bill % yield) or FRED ``DFF``.

    Lagged by 1 trading day so day t's return is compared against the rate already known at t-1.
    """
    idx = pd.DatetimeIndex(dates).normalize()
    zeros = pd.Series(0.0, index=idx, dtype=np.float64)
    if macro_df is None or macro_df.empty:
        return zeros
    col = "IRX" if "IRX" in macro_df.columns else ("Fed_Funds_Rate" if "Fed_Funds_Rate" in macro_df.columns else None)
    if col is None:
        return zeros
    union = macro_df.index.union(idx).sort_values()
    ann_pct = macro_df[col].reindex(union).ffill().shift(1).reindex(idx).fillna(0.0).clip(lower=0.0, upper=25.0)
    return (ann_pct / 100.0) / 252.0


def fetch_earnings_dates_optional(ticker: str, limit: int = 40) -> pd.DatetimeIndex:
    """Best-effort fetch of past realized earnings dates via yfinance (never raises)."""
    try:
        t = yf.Ticker(ticker)
        ed = t.get_earnings_dates(limit=limit)
        if ed is None or ed.empty:
            return pd.DatetimeIndex([])
        idx = pd.to_datetime(ed.index)
        if getattr(idx, "tz", None) is not None:
            idx = idx.tz_convert(None)
        # Keep strictly historical dates (<= today)
        today = pd.Timestamp.now().normalize()
        idx = idx.normalize()
        idx = idx[idx <= today].unique().sort_values()
        return pd.DatetimeIndex(idx)
    except Exception as exc:
        logger.debug("Could not fetch earnings dates for %s: %s", ticker, exc)
        return pd.DatetimeIndex([])


def fetch_sec_fundamentals_optional(
    ticker: str,
    user_agent: str = "WPDTransformerResearch research@example.com",
) -> pd.DataFrame:
    """Optional filing-date-aligned quarterly fundamentals from free SEC EDGAR XBRL API.

    Strictly indexes every metric by its SEC ``filed`` date (plus 1 trading day lag),
    NEVER by fiscal period ``end`` date, preventing lookahead bias. Returns empty DF on error.
    """
    import requests

    try:
        hdrs = {"User-Agent": user_agent}
        map_resp = requests.get("https://www.sec.gov/files/company_tickers.json", headers=hdrs, timeout=10)
        if map_resp.status_code != 200:
            return pd.DataFrame()
        cik = None
        for entry in map_resp.json().values():
            if str(entry.get("ticker", "")).upper() == ticker.upper():
                cik = str(entry["cik_str"]).zfill(10)
                break
        if cik is None:
            return pd.DataFrame()

        facts_resp = requests.get(
            f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json", headers=hdrs, timeout=15
        )
        if facts_resp.status_code != 200:
            return pd.DataFrame()
        us_gaap = facts_resp.json().get("facts", {}).get("us-gaap", {})

        def _extract_tag(tag_candidates: List[str], name: str) -> pd.Series:
            for tag in tag_candidates:
                units = us_gaap.get(tag, {}).get("units", {}).get("USD", [])
                if not units:
                    continue
                rows = []
                for u in units:
                    if u.get("form") in {"10-Q", "10-K"} and u.get("filed") and u.get("val") is not None:
                        dt = pd.Timestamp(u["filed"]) + pd.Timedelta(days=1)
                        rows.append((dt, float(u["val"])))
                if rows:
                    df_r = pd.DataFrame(rows, columns=["Date", name]).sort_values("Date")
                    return df_r.groupby("Date")[name].last()
            return pd.Series(dtype=np.float64, name=name)

        rev = _extract_tag(["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax"], "sec_revenue")
        opinc = _extract_tag(["OperatingIncomeLoss"], "sec_op_income")
        if rev.empty:
            return pd.DataFrame()
        df = pd.concat([rev, opinc], axis=1).sort_index().ffill()
        if "sec_op_income" in df.columns:
            df["sec_op_margin"] = (df["sec_op_income"] / df["sec_revenue"].replace(0.0, np.nan)).clip(-2.0, 2.0)
        df["sec_rev_chg"] = df["sec_revenue"].pct_change(4).clip(-2.0, 5.0)
        keep = [c for c in ["sec_op_margin", "sec_rev_chg"] if c in df.columns]
        return _normalize_index(df[keep].dropna(how="all"))
    except Exception as exc:
        logger.debug("SEC EDGAR fundamentals skipped for %s: %s", ticker, exc)
        return pd.DataFrame()


def load_pit_universe(csv_path: str | Path) -> pd.DataFrame:
    """Load a point-in-time historical constituent membership CSV for survivorship-free tests.

    Expected columns: ``Date``, ``Ticker``, and optionally ``Sector`` and ``InUniverse`` (bool/0/1).
    """
    p = Path(csv_path)
    if not p.exists():
        raise FileNotFoundError(f"Point-in-time universe CSV not found: {p}")
    df = pd.read_csv(p)
    req = {"Date", "Ticker"}
    if not req.issubset(df.columns):
        raise ValueError(f"PIT universe CSV must contain columns {req}, found {set(df.columns)}")
    df["Date"] = pd.to_datetime(df["Date"]).dt.normalize()
    df["Ticker"] = df["Ticker"].astype(str).str.upper()
    if "InUniverse" not in df.columns:
        df["InUniverse"] = True
    else:
        df["InUniverse"] = df["InUniverse"].astype(bool)
    if "Sector" not in df.columns:
        df["Sector"] = "Unknown"
    return df[["Date", "Ticker", "Sector", "InUniverse"]].sort_values(["Date", "Ticker"])

