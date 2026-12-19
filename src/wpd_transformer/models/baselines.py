"""Strong tabular & linear baselines on the exact same leak-free features and splits.

In quantitative equity forecasting, deep neural models MUST be benchmarked against:
  - Ridge Regression (L2-regularized linear model — surprisingly hard to beat!)
  - LightGBM (gradient boosted decision trees with strong regularization)
  - XGBoost (second GBDT family)
  - Rank/Inverse-Error Ensemble combining WPD-PatchTransformer + GBDT + Ridge
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import RobustScaler

logger = logging.getLogger(__name__)


@dataclass
class TabularPrediction:
    """Predictions from a tabular baseline aligned to validation & test splits."""

    name: str
    val_pred: np.ndarray
    test_pred: np.ndarray
    val_prob_up: Optional[np.ndarray] = None
    test_prob_up: Optional[np.ndarray] = None


def _clean_xy(X: np.ndarray, y: Optional[np.ndarray] = None) -> tuple[np.ndarray, Optional[np.ndarray]]:
    Xc = np.nan_to_num(np.asarray(X, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    yc = None if y is None else np.nan_to_num(np.asarray(y, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    return Xc, yc


def fit_predict_ridge(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    X_test: np.ndarray,
) -> TabularPrediction:
    """L2-regularized RidgeCV baseline with per-feature robust scaling fit on train only."""
    Xt, yt = _clean_xy(X_train, y_train)
    Xv, _ = _clean_xy(X_val)
    Xs, _ = _clean_xy(X_test)

    scaler = RobustScaler()
    Xt_s = np.clip(scaler.fit_transform(Xt), -6.0, 6.0)
    Xv_s = np.clip(scaler.transform(Xv), -6.0, 6.0)
    Xs_s = np.clip(scaler.transform(Xs), -6.0, 6.0)

    alphas = np.logspace(0, 5, 16)
    model = RidgeCV(alphas=alphas)
    model.fit(Xt_s, yt)
    return TabularPrediction(
        name="Ridge",
        val_pred=model.predict(Xv_s).astype(np.float64),
        test_pred=model.predict(Xs_s).astype(np.float64),
    )


def fit_predict_lightgbm(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    seed: int = 42,
) -> Optional[TabularPrediction]:
    """Heavily regularized LightGBM baseline with early stopping on validation split."""
    try:
        import lightgbm as lgb
    except ImportError:
        logger.info("lightgbm not installed; skipping LightGBM baseline.")
        return None

    Xt, yt = _clean_xy(X_train, y_train)
    Xv, yv = _clean_xy(X_val, y_val)
    Xs, _ = _clean_xy(X_test)

    model = lgb.LGBMRegressor(
        n_estimators=600,
        learning_rate=0.02,
        num_leaves=15,
        max_depth=4,
        min_child_samples=max(20, min(80, len(Xt) // 25)),
        subsample=0.75,
        subsample_freq=1,
        colsample_bytree=0.6,
        reg_alpha=1.0,
        reg_lambda=5.0,
        random_state=seed,
        n_jobs=1,
        verbose=-1,
    )
    try:
        model.fit(
            Xt,
            yt,
            eval_X=Xv,
            eval_y=yv,
            callbacks=[lgb.early_stopping(stopping_rounds=40, verbose=False)],
        )
    except TypeError:
        model.fit(
            Xt,
            yt,
            eval_set=[(Xv, yv)],
            callbacks=[lgb.early_stopping(stopping_rounds=40, verbose=False)],
        )
    return TabularPrediction(
        name="LightGBM",
        val_pred=model.predict(Xv).astype(np.float64),
        test_pred=model.predict(Xs).astype(np.float64),
    )


def fit_predict_xgboost(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    seed: int = 42,
) -> Optional[TabularPrediction]:
    """Heavily regularized XGBoost baseline with early stopping on validation split."""
    try:
        import xgboost as xgb
    except ImportError:
        logger.info("xgboost not installed; skipping XGBoost baseline.")
        return None

    Xt, yt = _clean_xy(X_train, y_train)
    Xv, yv = _clean_xy(X_val, y_val)
    Xs, _ = _clean_xy(X_test)

    model = xgb.XGBRegressor(
        n_estimators=600,
        learning_rate=0.02,
        max_depth=3,
        min_child_weight=max(10, min(50, len(Xt) // 30)),
        subsample=0.75,
        colsample_bytree=0.6,
        reg_alpha=1.0,
        reg_lambda=5.0,
        random_state=seed,
        early_stopping_rounds=40,
        eval_metric="mae",
        n_jobs=2,
        verbosity=0,
    )
    model.fit(Xt, yt, eval_set=[(Xv, yv)], verbose=False)
    return TabularPrediction(
        name="XGBoost",
        val_pred=model.predict(Xv).astype(np.float64),
        test_pred=model.predict(Xs).astype(np.float64),
    )


def blend_predictions_val_weighted(
    model_preds: Dict[str, Tuple[np.ndarray, np.ndarray]],
    y_val: np.ndarray,
    val_dates: Optional[np.ndarray] = None,
    mode: str = "auto",
    shrinkage: float = 0.5,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Standardize each model by val std and blend by shrunk validation IC.

    In cross-sectional panel mode (``val_dates`` supplied with multiple tickers per date),
    weights are derived from **mean daily cross-sectional Spearman rank IC** (NOT pooled IC),
    then shrunk toward equal weighting by ``shrinkage`` to prevent any single noisy fold
    from putting 100% weight on one weak model.
    """
    from scipy.stats import spearmanr

    names = list(model_preds.keys())
    use_cs = mode == "cross_sectional" or (mode == "auto" and val_dates is not None and len(set(val_dates)) < len(y_val) / 2.0)

    def _score_ic(vp: np.ndarray, yv: np.ndarray) -> float:
        if np.std(vp) <= 1e-8 or np.std(yv) <= 1e-8:
            return 0.0
        if use_cs and val_dates is not None:
            daily_ics = []
            for d in np.unique(val_dates):
                m = val_dates == d
                if np.sum(m) >= 5 and np.std(vp[m]) > 1e-8 and np.std(yv[m]) > 1e-8:
                    s = float(spearmanr(vp[m], yv[m]).statistic)
                    if np.isfinite(s):
                        daily_ics.append(s)
            return float(np.mean(daily_ics)) if daily_ics else 0.0
        s = float(spearmanr(vp, yv).statistic)
        return s if np.isfinite(s) else 0.0

    raw_weights: Dict[str, float] = {}
    val_stds: Dict[str, float] = {}
    for name in names:
        vp, _ = model_preds[name]
        vp = np.asarray(vp, dtype=np.float64)
        sd = float(np.std(vp))
        val_stds[name] = sd if sd > 1e-8 else 1.0
        ic = _score_ic(vp, y_val)
        raw_weights[name] = max(ic, 0.0)

    eq_w = 1.0 / len(names)
    total_w = sum(raw_weights.values())
    if total_w <= 1e-8:
        weights = {n: eq_w for n in names}
    else:
        sh = float(np.clip(shrinkage, 0.0, 1.0))
        weights = {n: (1.0 - sh) * (raw_weights[n] / total_w) + sh * eq_w for n in names}

    blended = np.zeros_like(np.asarray(model_preds[names[0]][1], dtype=np.float64))
    for n in names:
        _, tp = model_preds[n]
        blended += weights[n] * (np.asarray(tp, dtype=np.float64) / val_stds[n])
    return blended, weights
