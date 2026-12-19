"""Combinatorial Purged Cross-Validation (CPCV) & Probability of Backtest Overfitting (PBO).

References:
  - López de Prado (2018), *Advances in Financial Machine Learning*, Ch. 12 (CPCV).
  - Bailey, Borwein, López de Prado & Zhu (2017), *The Probability of Backtest Overfitting* (CSCV/PBO).
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class CPCVSplit:
    split_id: int
    test_groups: Tuple[int, ...]
    train_dates: pd.DatetimeIndex
    val_dates: pd.DatetimeIndex
    test_dates: pd.DatetimeIndex
    purge_days: int
    embargo_days: int


def make_cpcv_splits(
    all_dates: pd.DatetimeIndex,
    n_groups: int = 6,
    n_test_groups: int = 2,
    purge_days: int = 5,
    embargo_days: int = 5,
    val_ratio: float = 0.15,
) -> List[CPCVSplit]:
    """Generate all C(n_groups, n_test_groups) purged & embargoed combinatorial splits."""
    dates = pd.DatetimeIndex(sorted(all_dates.unique()))
    n = len(dates)
    if n_groups < 3 or n_test_groups < 1 or n_test_groups >= n_groups:
        raise ValueError(f"Invalid CPCV settings: n_groups={n_groups}, n_test_groups={n_test_groups}")

    group_bounds = np.linspace(0, n, n_groups + 1, dtype=int)
    groups = [(int(group_bounds[i]), int(group_bounds[i + 1])) for i in range(n_groups)]

    splits: List[CPCVSplit] = []
    for s_id, test_combo in enumerate(itertools.combinations(range(n_groups), n_test_groups)):
        is_test = np.zeros(n, dtype=bool)
        is_excluded = np.zeros(n, dtype=bool)
        for g in test_combo:
            lo, hi = groups[g]
            is_test[lo:hi] = True
            # Purge before test block start; purge + embargo after test block end
            p_lo = max(0, lo - purge_days)
            p_hi = min(n, hi + purge_days + embargo_days)
            is_excluded[p_lo:p_hi] = True

        train_candidates = np.flatnonzero(~is_excluded)
        if train_candidates.size < 40:
            continue
        # Reserve chronological tail of train_candidates as validation (purged from train)
        val_len = max(20, int(train_candidates.size * val_ratio))
        val_idx = train_candidates[-val_len:]
        tr_raw = train_candidates[:-val_len]
        # Drop any train index within purge_days of val_idx start
        val_start_pos = int(val_idx[0])
        tr_idx = tr_raw[tr_raw < val_start_pos - purge_days]
        if tr_idx.size < 30:
            continue

        splits.append(
            CPCVSplit(
                split_id=s_id,
                test_groups=test_combo,
                train_dates=dates[tr_idx],
                val_dates=dates[val_idx],
                test_dates=dates[np.flatnonzero(is_test)],
                purge_days=purge_days,
                embargo_days=embargo_days,
            )
        )
    return splits


def compute_pbo_cscv(
    returns_matrix: np.ndarray,
    n_partitions: int = 8,
    max_combos: int = 250,
    seed: int = 42,
) -> Dict[str, object]:
    """Compute Probability of Backtest Overfitting (PBO) via CSCV.

    Args:
        returns_matrix: Array of shape ``(T, M)`` with daily returns for ``M >= 2`` strategies.
        n_partitions: Even number of sequential partitions ``S`` (e.g. 8 or 10).
        max_combos: Cap on combinations evaluated for runtime safety.

    Returns:
        Dict with ``PBO`` in [0, 1] (probability that the IS-best strategy underperforms
        the median OOS), ``Median_OOS_Rank``, ``Logit_Mean``, and ``Degradation_Slope``.
    """
    M_mat = np.asarray(returns_matrix, dtype=np.float64)
    if M_mat.ndim != 2 or M_mat.shape[1] < 2:
        raise ValueError("returns_matrix must be 2D (T, M) with M >= 2 strategies.")
    t, m = M_mat.shape
    s = n_partitions if n_partitions % 2 == 0 else n_partitions - 1
    s = max(4, min(s, t // 10))
    if s % 2 != 0:
        s -= 1
    bounds = np.linspace(0, t, s + 1, dtype=int)
    chunks = [M_mat[bounds[i] : bounds[i + 1]] for i in range(s)]

    all_combos = list(itertools.combinations(range(s), s // 2))
    if len(all_combos) > max_combos:
        rng = np.random.default_rng(seed)
        pick = rng.choice(len(all_combos), size=max_combos, replace=False)
        combos = [all_combos[int(i)] for i in pick]
    else:
        combos = all_combos

    def _sharpe_vec(r: np.ndarray) -> np.ndarray:
        mu = np.mean(r, axis=0)
        sd = np.std(r, axis=0, ddof=1)
        return np.where(sd > 1e-12, mu / sd * math.sqrt(252.0), 0.0)

    logits: List[float] = []
    oos_ranks: List[float] = []
    is_best_srs: List[float] = []
    oos_sel_srs: List[float] = []

    all_idx = set(range(s))
    for is_set in combos:
        oos_set = sorted(all_idx - set(is_set))
        r_is = np.concatenate([chunks[i] for i in is_set], axis=0)
        r_oos = np.concatenate([chunks[i] for i in oos_set], axis=0)

        sr_is = _sharpe_vec(r_is)
        sr_oos = _sharpe_vec(r_oos)

        best_idx = int(np.argmax(sr_is))
        is_best_srs.append(float(sr_is[best_idx]))
        oos_sel_srs.append(float(sr_oos[best_idx]))

        # Relative rank omega in (0, 1) among M strategies in OOS
        rank = float(np.sum(sr_oos <= sr_oos[best_idx])) / float(m + 1)
        rank = float(np.clip(rank, 1e-4, 1.0 - 1e-4))
        oos_ranks.append(rank)
        logits.append(math.log(rank / (1.0 - rank)))

    logits_arr = np.asarray(logits, dtype=np.float64)
    pbo = float(np.mean(logits_arr <= 0.0))

    # Performance degradation slope: OOS Sharpe vs IS Sharpe of winner
    if np.std(is_best_srs) > 1e-9:
        slope = float(np.polyfit(is_best_srs, oos_sel_srs, 1)[0])
    else:
        slope = 0.0

    return {
        "PBO": pbo,
        "Median_OOS_Rank": float(np.median(oos_ranks)),
        "Logit_Mean": float(np.mean(logits_arr)),
        "Degradation_Slope": slope,
        "N_Combos": int(len(combos)),
        "N_Strategies": int(m),
        "IS_Winner_Mean_Sharpe": float(np.mean(is_best_srs)),
        "OOS_Selected_Mean_Sharpe": float(np.mean(oos_sel_srs)),
    }
