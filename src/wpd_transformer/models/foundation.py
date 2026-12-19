"""Statistical & optional zero-shot time-series foundation-model benchmark adapters.

Provides:
  - Always-available offline statistical baselines: ``VolScaledMomentum`` & ``AR(1)``
  - Optional zero-shot foundation model adapter for Amazon Chronos (``chronos-forecasting``)
    when installed; skips gracefully with an informative log if absent (never fabricates scores).
"""

from __future__ import annotations

import logging
from typing import Dict, Optional

import numpy as np
import pandas as pd

from wpd_transformer.models.baselines import TabularPrediction

logger = logging.getLogger(__name__)


def fit_predict_ar1(
    y_train_series: pd.Series,
    test_dates: pd.DatetimeIndex,
    horizon: int = 5,
    val_dates: Optional[pd.DatetimeIndex] = None,
) -> TabularPrediction:
    """Strictly causal AR(1) baseline fit on training returns."""
    r = y_train_series.dropna().to_numpy(dtype=np.float64)
    if len(r) < 30:
        phi, mu = 0.0, 0.0
    else:
        x, y = r[:-1], r[1:]
        x_c = x - x.mean()
        denom = float(np.dot(x_c, x_c))
        phi = float(np.clip(np.dot(x_c, y - y.mean()) / denom, -0.8, 0.8)) if denom > 1e-12 else 0.0
        mu = float(np.mean(y) - phi * np.mean(x))

    # Multi-step AR(1) forecast from observed lag at date t (never uses future target)
    full = y_train_series.copy()
    last_val = float(full.iloc[-1]) if len(full) > 0 else 0.0

    def _predict_on(idx: pd.DatetimeIndex) -> np.ndarray:
        vals = full.reindex(idx).fillna(last_val).to_numpy(dtype=np.float64)
        # h-step expected sum approximation
        gain = sum(phi**k for k in range(1, horizon + 1))
        return mu * horizon + gain * (vals - mu / max(1e-6, 1.0 - phi)) * 0.01

    vp = _predict_on(val_dates) if val_dates is not None else np.zeros(0, dtype=np.float64)
    tp = _predict_on(test_dates)
    return TabularPrediction(name="AR1", val_pred=vp, test_pred=tp)


def predict_momentum_signal(
    raw_df_val: pd.DataFrame,
    raw_df_test: pd.DataFrame,
    col: str = "log_ret_20d",
) -> Optional[TabularPrediction]:
    """Vol-normalized trailing 20d time-series momentum baseline (strictly causal)."""
    if col not in raw_df_test.columns:
        return None
    vol_col = "vol_yz_20" if "vol_yz_20" in raw_df_test.columns else None

    def _sig(df: pd.DataFrame) -> np.ndarray:
        mom = df[col].to_numpy(dtype=np.float64)
        if vol_col and vol_col in df.columns:
            vol = np.clip(df[vol_col].to_numpy(dtype=np.float64), 0.003, 0.25)
            return mom / vol
        return mom

    return TabularPrediction(name="TS-Momentum20d", val_pred=_sig(raw_df_val), test_pred=_sig(raw_df_test))


def try_predict_chronos_zeroshot(
    close_series: pd.Series,
    test_dates: pd.DatetimeIndex,
    horizon: int = 5,
    context_len: int = 64,
    model_id: str = "amazon/chronos-t5-tiny",
    max_eval_dates: int = 120,
) -> Optional[Dict[str, np.ndarray]]:
    """Optional zero-shot Chronos foundation-model forecast benchmark.

    Requires ``pip install chronos-forecasting``. Returns None cleanly if not installed.
    """
    try:
        import torch
        from chronos import ChronosPipeline
    except ImportError:
        logger.info("chronos-forecasting not installed; skipping zero-shot Chronos benchmark.")
        return None

    try:
        pipe = ChronosPipeline.from_pretrained(model_id, torch_dtype=torch.float32)
        eval_dates = list(test_dates)[-max_eval_dates:]
        preds = []
        for dt in eval_dates:
            hist = close_series.loc[:dt].dropna().to_numpy(dtype=np.float32)[-context_len:]
            if len(hist) < 16:
                preds.append(0.0)
                continue
            fc = pipe.predict(torch.tensor(hist), prediction_length=horizon, num_samples=20)
            med_end = float(np.median(fc[0, :, -1].numpy()))
            preds.append(float(np.log(max(med_end, 1e-6) / max(float(hist[-1]), 1e-6))))
        return {"dates": np.asarray(eval_dates), "pred": np.asarray(preds, dtype=np.float64)}
    except Exception as exc:
        logger.warning("Chronos zero-shot benchmark failed (%s); skipping.", exc)
        return None
