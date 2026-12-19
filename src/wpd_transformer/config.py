"""Typed dataclass configuration with YAML loading and CLI override support."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml


DEFAULT_SECTOR_STOCKS: Dict[str, List[str]] = {
    "Technology": ["AAPL", "MSFT", "GOOGL", "NVDA", "AMD", "INTC", "CSCO", "ADBE", "ORCL", "IBM"],
    "Healthcare": ["JNJ", "PFE", "MRK", "ABT", "LLY", "UNH", "TMO", "MDT", "BMY", "GILD"],
    "Financials": ["JPM", "BAC", "WFC", "C", "GS", "MS", "AXP", "BLK", "SCHW", "PNC"],
    "Consumer_Discretionary": ["AMZN", "TSLA", "HD", "NKE", "SBUX", "MCD", "LOW", "TJX", "F", "GM"],
    "Industrials": ["BA", "CAT", "GE", "HON", "MMM", "UNP", "LMT", "FDX", "DE", "CSX"],
    "Energy": ["XOM", "CVX", "SLB", "COP", "EOG", "OXY", "VLO", "MPC", "PSX", "KMI"],
    "Utilities": ["NEE", "DUK", "SO", "D", "EXC", "AEP", "SRE", "XEL", "PEG", "ED"],
    "Consumer_Staples": ["PG", "KO", "PEP", "WMT", "COST", "PM", "MO", "CL", "KMB", "GIS"],
    "Communication_Services": ["META", "NFLX", "DIS", "VZ", "T", "CMCSA", "CHTR", "TMUS", "EA", "TTWO"],
    "Materials": ["LIN", "SHW", "ECL", "DOW", "NEM", "FCX", "APD", "NUE", "MLM", "VMC"],
}

SECTOR_ETF_MAP: Dict[str, str] = {
    "Technology": "XLK",
    "Healthcare": "XLV",
    "Financials": "XLF",
    "Consumer_Discretionary": "XLY",
    "Industrials": "XLI",
    "Energy": "XLE",
    "Utilities": "XLU",
    "Consumer_Staples": "XLP",
    "Communication_Services": "XLC",
    "Materials": "XLB",
}

DEFAULT_MACRO_PROXIES: List[str] = [
    "^VIX",
    "^TNX",
    "^IRX",
    "^TYX",
    "SPY",
    "QQQ",
    "TLT",
    "HYG",
    "GLD",
    "DX-Y.NYB",
    "CL=F",
]


@dataclass
class DataConfig:
    start_date: Optional[str] = "2016-01-01"
    end_date: Optional[str] = None
    period: str = "10y"
    cache_dir: str = "data_cache"
    use_cache: bool = True
    use_fred: bool = False
    use_sector_etfs: bool = True
    use_earnings_events: bool = False
    use_sec_fundamentals: bool = False
    pit_universe_csv: Optional[str] = None
    macro_proxies: List[str] = field(default_factory=lambda: list(DEFAULT_MACRO_PROXIES))
    default_ticker: str = "MSFT"
    panel_tickers: Dict[str, List[str]] = field(
        default_factory=lambda: {k: list(v) for k, v in DEFAULT_SECTOR_STOCKS.items()}
    )


@dataclass
class WaveletConfig:
    enabled: bool = True
    wavelet: str = "db2"
    level: int = 3
    method: str = "modwpt"  # 'modwpt', 'rolling_wpd', or 'learnable'
    rolling_window: int = 64
    learnable_reg_weight: float = 0.05

    @property
    def num_bands(self) -> int:
        return 2 ** self.level if self.enabled else 1


@dataclass
class FeatureConfig:
    horizons: List[int] = field(default_factory=lambda: [1, 5, 20])
    primary_horizon: int = 5
    target_type: str = "excess_vol_norm"  # raw | excess | sector_excess_vol_norm | vol_norm | excess_vol_norm
    cross_sectional_zscore: bool = True
    clip_zscore: float = 5.0
    vol_window: int = 20

    @property
    def primary_horizon_idx(self) -> int:
        if self.primary_horizon not in self.horizons:
            raise ValueError(
                f"primary_horizon={self.primary_horizon} must be in horizons={self.horizons}"
            )
        return self.horizons.index(self.primary_horizon)


@dataclass
class ModelConfig:
    seq_length: int = 64
    patch_len: int = 8
    patch_stride: int = 4
    d_model: int = 64
    nhead: int = 4
    num_layers: int = 2
    ffn_mult: float = 2.0
    dropout: float = 0.2
    drop_path: float = 0.1
    use_revin: bool = True
    use_spectral_attn: bool = True
    use_freq_gating: bool = True
    use_asset_embeddings: bool = True
    use_cross_sectional_attn: bool = False
    use_learnable_wavelet: bool = False
    embedding_dim: int = 8
    quantiles: List[float] = field(default_factory=lambda: [0.1, 0.5, 0.9])


@dataclass
class TrainingConfig:
    epochs: int = 40
    batch_size: int = 128
    lr: float = 1e-3
    weight_decay: float = 1e-2
    warmup_ratio: float = 0.1
    grad_clip: float = 1.0
    patience: int = 8
    ema_decay: float = 0.995
    use_amp: bool = True
    seeds: List[int] = field(default_factory=lambda: [42, 1337])
    num_workers: int = 0
    huber_delta: float = 1.5
    ic_loss_weight: float = 0.3
    quantile_loss_weight: float = 0.5
    dir_loss_weight: float = 0.25
    primary_horizon_weight: float = 1.0
    aux_horizon_weight: float = 0.35


@dataclass
class CVConfig:
    n_splits: int = 4
    min_train_days: int = 756
    val_ratio: float = 0.2
    test_days: int = 252
    embargo_days: int = 5
    expanding: bool = True


@dataclass
class BacktestConfig:
    transaction_cost_bps: float = 5.0
    slippage_bps: float = 2.0
    short_borrow_bps_annual: float = 50.0
    target_volatility: float = 0.15
    max_leverage: float = 1.5
    signal_deadzone: float = 0.15
    signal_smoothing: float = 0.3
    long_only: bool = False
    top_k_frac: float = 0.2
    rebalance_every: int = 5
    use_dynamic_rf: bool = True
    conformal_alpha: float = 0.20
    conformal_gamma: float = 0.05
    conformal_window: int = 120
    portfolio_method: str = "hysteresis"  # 'equal_topk', 'hysteresis', or 'mvo_turnover'
    exit_top_frac: float = 0.35
    mvo_risk_aversion: float = 10.0
    mvo_turnover_penalty: float = 0.002
    mvo_max_weight: float = 0.20
    use_multi_horizon_blend: bool = True
    ensemble_shrinkage: float = 0.5
    use_mlflow: bool = False


@dataclass
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    wavelet: WaveletConfig = field(default_factory=WaveletConfig)
    features: FeatureConfig = field(default_factory=FeatureConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    cv: CVConfig = field(default_factory=CVConfig)
    backtest: BacktestConfig = field(default_factory=BacktestConfig)
    output_dir: str = "outputs"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def save_yaml(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("w", encoding="utf-8") as f:
            yaml.safe_dump(self.to_dict(), f, sort_keys=False)
        return p


def _update_dataclass(obj: Any, values: Dict[str, Any]) -> None:
    for key, val in values.items():
        if not hasattr(obj, key):
            raise ValueError(f"Unknown configuration key '{key}' for {type(obj).__name__}")
        setattr(obj, key, val)


def load_config(path: Optional[str | Path] = None) -> Config:
    """Load configuration from a YAML file, falling back to defaults."""
    cfg = Config()
    if path is None:
        return cfg
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Config file not found: {p}")
    with p.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    section_map = {
        "data": cfg.data,
        "wavelet": cfg.wavelet,
        "features": cfg.features,
        "model": cfg.model,
        "training": cfg.training,
        "cv": cfg.cv,
        "backtest": cfg.backtest,
    }
    for key, val in raw.items():
        if key in section_map and isinstance(val, dict):
            _update_dataclass(section_map[key], val)
        elif key == "output_dir":
            cfg.output_dir = str(val)
        else:
            raise ValueError(f"Unknown top-level config section: {key}")

    # Validate consistency
    _ = cfg.features.primary_horizon_idx
    if cfg.wavelet.level < 1 or cfg.wavelet.level > 5:
        raise ValueError(f"wavelet.level must be in [1, 5], got {cfg.wavelet.level}")
    if cfg.model.d_model % cfg.model.nhead != 0:
        raise ValueError(
            f"model.d_model ({cfg.model.d_model}) must be divisible by nhead ({cfg.model.nhead})"
        )
    if cfg.model.patch_len > cfg.model.seq_length:
        raise ValueError(
            f"model.patch_len ({cfg.model.patch_len}) cannot exceed seq_length ({cfg.model.seq_length})"
        )
    return cfg
