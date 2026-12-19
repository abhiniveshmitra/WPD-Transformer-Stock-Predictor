"""Strictly causal Wavelet Packet Decomposition (MODWPT & rolling WPD).

Why the original ``pywt.WaveletPacket(..., mode='symmetric')`` leaks future data:
  Symmetric discrete wavelet packet decomposition computes coefficients at time t
  using future observations t+1, t+2, ..., T inside the same split. In backtesting,
  that injects severe lookahead bias into both validation and test metrics.

Our default transform (``causal_modwpt``) implements the Maximal Overlap Discrete
Wavelet Packet Transform (MODWPT; Percival & Walden, 2000) as a strictly causal,
shift-invariant à trous FIR filter bank:

    W_{j, 2n}[t]   = sum_{l=0}^{L-1} h_l * W_{j-1, n}[t - l * 2^{j-1}]   (if n even; else g_l)
    W_{j, 2n+1}[t] = sum_{l=0}^{L-1} g_l * W_{j-1, n}[t - l * 2^{j-1}]   (if n even; else h_l)

with sequency (Gray-code) frequency ordering, so packet k in 0..2^J-1 strictly
increases from lowest frequency (trend) to highest frequency (microstructure noise).

Every output value W_{J, k}[t] depends ONLY on x[s] for s <= t.
Warmup rows t < (L - 1) * (2^J - 1) are masked to NaN so boundary artifacts never
enter training or evaluation.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
import pywt


def get_modwt_filters(wavelet: str = "db2") -> Tuple[np.ndarray, np.ndarray]:
    """Return MODWT scaling (low-pass) and wavelet (high-pass) filters.

    Uses ``rec_lo`` / ``rec_hi`` (reversed ``dec_lo`` / ``dec_hi`` in PyWavelets)
    scaled by ``1 / sqrt(2)`` so that:
      - ``sum(h) == 1.0``, ``sum(g) == 0.0``
      - ``sum(h**2) == 0.5``, ``sum(g**2) == 0.5``
      - Low-pass phase response has minimal causal delay for Daubechies families.
    """
    w = pywt.Wavelet(wavelet)
    if not w.orthogonal:
        raise ValueError(
            f"Wavelet '{wavelet}' is not orthogonal. Use an orthogonal family such as "
            "'haar', 'db2', 'db3', 'db4', 'sym4', or 'coif1'."
        )
    # Note: in PyWavelets, w.rec_lo is the minimum-phase scaling filter for dbN,
    # while w.dec_lo is its time reversal. Both satisfy exact QMF orthogonality.
    h = np.asarray(w.rec_lo, dtype=np.float64) / np.sqrt(2.0)
    g = np.asarray(w.rec_hi, dtype=np.float64) / np.sqrt(2.0)
    return h, g


def modwpt_warmup(wavelet: str = "db2", level: int = 3) -> int:
    """Exact number of leading samples needed for fully causal MODWPT support."""
    w = pywt.Wavelet(wavelet)
    filter_len = len(w.dec_lo)
    return (filter_len - 1) * (2**level - 1)


def _causal_atrous_conv_1d(x: np.ndarray, filt: np.ndarray, dilation: int) -> np.ndarray:
    """Compute strictly causal dilated FIR convolution along axis 0.

    y[t] = sum_{l=0}^{L-1} filt[l] * x[t - l * dilation]

    For t < l * dilation, indices are clamped to 0 (left-only causal edge pad);
    callers mask the full warmup prefix to NaN.
    """
    n = x.shape[0]
    out = np.zeros_like(x, dtype=np.float64)
    idx_base = np.arange(n)
    for l, coef in enumerate(filt):
        if coef == 0.0:
            continue
        lag = l * dilation
        if lag == 0:
            out += coef * x
        else:
            src_idx = np.maximum(idx_base - lag, 0)
            out += coef * x[src_idx]
    return out


def causal_modwpt_1d(
    x: np.ndarray,
    wavelet: str = "db2",
    level: int = 3,
    mask_warmup: bool = True,
) -> np.ndarray:
    """Apply strictly causal sequency-ordered MODWPT to a 1D array.

    Args:
        x: 1D array of shape ``(T,)``. Leading NaNs are respected causally;
           interior NaNs are forward-filled only (never backfilled).
        wavelet: Orthogonal PyWavelets name (e.g. 'haar', 'db2', 'db4', 'sym4').
        level: Decomposition depth J. Produces ``K = 2**J`` frequency packets.
        mask_warmup: If True, set the exact causal warmup rows to NaN.

    Returns:
        np.ndarray of shape ``(T, 2**level)`` ordered from lowest to highest frequency.
    """
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"Expected 1D input, got shape {arr.shape}")
    t = arr.shape[0]
    k_bands = 2**level
    result = np.full((t, k_bands), np.nan, dtype=np.float64)

    valid_idx = np.flatnonzero(np.isfinite(arr))
    if valid_idx.size == 0:
        return result

    start = int(valid_idx[0])
    sub = arr[start:].copy()
    # Causal-only forward fill for any interior NaNs
    if not np.all(np.isfinite(sub)):
        sub = pd.Series(sub).ffill().to_numpy(dtype=np.float64, copy=True)

    h, g = get_modwt_filters(wavelet)
    packets: List[np.ndarray] = [sub]

    for j in range(1, level + 1):
        dilation = 2 ** (j - 1)
        next_packets: List[np.ndarray] = []
        for n, parent in enumerate(packets):
            if n % 2 == 0:
                low_child = _causal_atrous_conv_1d(parent, h, dilation)
                high_child = _causal_atrous_conv_1d(parent, g, dilation)
            else:
                # Sequency (Gray-code) swap so packet indices stay monotonically ordered in frequency
                low_child = _causal_atrous_conv_1d(parent, g, dilation)
                high_child = _causal_atrous_conv_1d(parent, h, dilation)
            next_packets.append(low_child)
            next_packets.append(high_child)
        packets = next_packets

    stacked = np.column_stack(packets)
    if mask_warmup:
        warmup = modwpt_warmup(wavelet, level)
        if warmup > 0:
            stacked[: min(warmup, stacked.shape[0]), :] = np.nan

    result[start:, :] = stacked
    return result


def causal_modwpt_2d(
    X: np.ndarray,
    wavelet: str = "db2",
    level: int = 3,
    mask_warmup: bool = True,
) -> np.ndarray:
    """Apply strictly causal MODWPT independently to each column of a 2D array.

    Args:
        X: Array of shape ``(T, C)``.
    Returns:
        Array of shape ``(T, C, 2**level)``.
    """
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D input (T, C), got shape {arr.shape}")
    t, c = arr.shape
    k = 2**level
    out = np.full((t, c, k), np.nan, dtype=np.float64)
    for col_idx in range(c):
        out[:, col_idx, :] = causal_modwpt_1d(
            arr[:, col_idx], wavelet=wavelet, level=level, mask_warmup=mask_warmup
        )
    return out


def causal_rolling_wpd_1d(
    x: np.ndarray,
    wavelet: str = "db2",
    level: int = 2,
    window: int = 64,
) -> np.ndarray:
    """Causal trailing-window PyWavelets WPD keeping only the final endpoint sample.

    Provided for ablation comparison against ``causal_modwpt_1d`` (which is far faster,
    shift-invariant, and has shorter warmup). Strictly causal by construction because
    each row t only sees ``x[t - window + 1 : t + 1]``.
    """
    arr = np.asarray(x, dtype=np.float64)
    t = arr.shape[0]
    k = 2**level
    out = np.full((t, k), np.nan, dtype=np.float64)
    if t < window:
        return out

    # Pre-check minimum valid length supported by pywt
    template_wp = pywt.WaveletPacket(
        data=np.zeros(window), wavelet=wavelet, mode="symmetric", maxlevel=level
    )
    node_paths = [node.path for node in template_wp.get_level(level, "freq")]

    for end in range(window - 1, t):
        seg = np.array(arr[end - window + 1 : end + 1], dtype=np.float64, copy=True)
        if not np.all(np.isfinite(seg)):
            continue
        wp = pywt.WaveletPacket(data=seg, wavelet=wavelet, mode="symmetric", maxlevel=level)
        for b_idx, path in enumerate(node_paths):
            rec_wp = pywt.WaveletPacket(data=None, wavelet=wavelet, mode="symmetric", maxlevel=level)
            rec_wp[path] = wp[path].data
            rec = rec_wp.reconstruct(update=True)
            out[end, b_idx] = rec[window - 1] if len(rec) >= window else rec[-1]
    return out


def decompose_features(
    X: np.ndarray,
    wavelet: str = "db2",
    level: int = 3,
    method: str = "modwpt",
    rolling_window: int = 64,
    enabled: bool = True,
) -> np.ndarray:
    """Decompose a 2D feature matrix ``(T, C)`` into ``(T, C, K)``.

    When ``enabled=False``, returns ``X[:, :, None]`` (for clean ablation studies).
    """
    arr = np.asarray(X, dtype=np.float64)
    if not enabled:
        return arr[:, :, None]
    if method == "modwpt":
        return causal_modwpt_2d(arr, wavelet=wavelet, level=level, mask_warmup=True)
    if method == "rolling_wpd":
        t, c = arr.shape
        k = 2**level
        out = np.full((t, c, k), np.nan, dtype=np.float64)
        for col_idx in range(c):
            out[:, col_idx, :] = causal_rolling_wpd_1d(
                arr[:, col_idx], wavelet=wavelet, level=level, window=rolling_window
            )
        return out
    raise ValueError(f"Unknown wavelet method '{method}'. Expected 'modwpt' or 'rolling_wpd'.")


def compute_wavelet_energy_ratios(
    bands: np.ndarray,
    window: int = 20,
    eps: float = 1e-12,
) -> np.ndarray:
    """Compute strictly causal rolling normalized energy share per frequency band.

    Args:
        bands: Array of shape ``(T, K)`` for a single series.
    Returns:
        Array of shape ``(T, K)`` whose rows sum to 1 (after causal warmup).
    """
    df_sq = pd.DataFrame(bands**2)
    rolling_e = df_sq.rolling(window=window, min_periods=window).sum()
    denom = rolling_e.sum(axis=1).replace(0.0, np.nan) + eps
    ratios = rolling_e.div(denom, axis=0)
    return ratios.to_numpy(dtype=np.float64)


def band_labels(level: int = 3) -> List[str]:
    """Human-readable sequency-ordered frequency band names for plotting."""
    k = 2**level
    if k == 2:
        return ["Low (Trend)", "High (Noise)"]
    if k == 4:
        return ["B0 Trend", "B1 Cycle-Slow", "B2 Cycle-Fast", "B3 HF-Noise"]
    labels = []
    for i in range(k):
        f_lo = i / (2 * k)
        f_hi = (i + 1) / (2 * k)
        labels.append(f"B{i} [{f_lo:.3f}-{f_hi:.3f} cyc/d]")
    return labels


def legacy_noncausal_wpd_2d(X: np.ndarray, wavelet: str = "db3", level: int = 2) -> np.ndarray:
    """Reproduces the legacy non-causal symmetric WPD strictly for educational leakage demos.

    WARNING: Do NOT use for training or evaluation — leaks future values across time!
    """
    arr = np.asarray(X, dtype=np.float64)
    t, c = arr.shape
    k = 2**level
    out = np.full((t, c, k), np.nan, dtype=np.float64)
    for col_idx in range(c):
        vals = pd.Series(arr[:, col_idx]).ffill().fillna(0.0).to_numpy(dtype=np.float64, copy=True)
        wp = pywt.WaveletPacket(data=vals, wavelet=wavelet, mode="symmetric", maxlevel=level)
        nodes = [node.path for node in wp.get_level(level, "natural")]
        for b_idx, path in enumerate(nodes):
            new_wp = pywt.WaveletPacket(data=None, wavelet=wavelet, mode="symmetric", maxlevel=level)
            new_wp[path] = wp[path].data
            rec = new_wp.reconstruct(update=True)
            if len(rec) < t:
                rec = np.pad(rec, (0, t - len(rec)), mode="constant")
            else:
                rec = rec[:t]
            out[:, col_idx, b_idx] = rec
    return out


def verify_causality(
    wavelet: str = "db2",
    level: int = 3,
    method: str = "modwpt",
    rolling_window: int = 64,
    n_samples: int = 200,
    cut_index: int = 130,
    seed: int = 0,
) -> float:
    """Return max absolute difference in outputs [0..cut_index] after perturbing [cut_index+1:]."""
    rng = np.random.default_rng(seed)
    x = rng.normal(0.0, 1.0, size=(n_samples, 1))
    x_perturbed = x.copy()
    x_perturbed[cut_index + 1 :] += 100.0 * rng.normal(size=(n_samples - cut_index - 1, 1))

    y1 = decompose_features(x, wavelet=wavelet, level=level, method=method, rolling_window=rolling_window)
    y2 = decompose_features(
        x_perturbed, wavelet=wavelet, level=level, method=method, rolling_window=rolling_window
    )
    a = y1[: cut_index + 1]
    b = y2[: cut_index + 1]
    mask = np.isfinite(a) & np.isfinite(b)
    if not np.any(mask):
        return 0.0
    return float(np.max(np.abs(a[mask] - b[mask])))
