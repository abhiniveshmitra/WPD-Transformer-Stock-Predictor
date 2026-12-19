"""Causal Wavelet Packet Patch Transformer for stock return forecasting."""

from wpd_transformer.config import (
    BacktestConfig,
    Config,
    CVConfig,
    DataConfig,
    FeatureConfig,
    ModelConfig,
    TrainingConfig,
    WaveletConfig,
    load_config,
)

__version__ = "3.0.0"

__all__ = [
    "__version__",
    "Config",
    "DataConfig",
    "WaveletConfig",
    "FeatureConfig",
    "ModelConfig",
    "TrainingConfig",
    "CVConfig",
    "BacktestConfig",
    "load_config",
]
