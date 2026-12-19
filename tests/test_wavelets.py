"""Mathematical unit tests for strictly causal MODWPT."""

from __future__ import annotations

import numpy as np
import pytest

from wpd_transformer.wavelets import (
    causal_modwpt_1d,
    compute_wavelet_energy_ratios,
    get_modwt_filters,
    modwpt_warmup,
)


def test_modwt_filter_normalization() -> None:
    for w in ["haar", "db2", "db3", "db4", "sym4"]:
        h, g = get_modwt_filters(w)
        np.testing.assert_allclose(np.sum(h), 1.0, atol=1e-10)
        np.testing.assert_allclose(np.sum(g), 0.0, atol=1e-10)
        np.testing.assert_allclose(np.sum(h**2), 0.5, atol=1e-10)
        np.testing.assert_allclose(np.sum(g**2), 0.5, atol=1e-10)


def test_constant_signal_goes_only_to_band_zero() -> None:
    x = np.full(150, 3.14)
    bands = causal_modwpt_1d(x, wavelet="db2", level=3, mask_warmup=True)
    valid = bands[np.all(np.isfinite(bands), axis=1)]
    assert valid.shape[0] == 150 - modwpt_warmup("db2", 3)
    np.testing.assert_allclose(valid[:, 0], 3.14, atol=1e-10)
    np.testing.assert_allclose(valid[:, 1:], 0.0, atol=1e-10)


def test_parseval_energy_conservation_white_noise() -> None:
    rng = np.random.default_rng(42)
    x = rng.normal(0.0, 1.0, size=20000)
    bands = causal_modwpt_1d(x, wavelet="db2", level=3, mask_warmup=True)
    w = modwpt_warmup("db2", 3)
    in_var = float(np.var(x[w:]))
    band_var_sum = float(np.sum(np.var(bands[w:], axis=0)))
    # MODWPT preserves variance asymptotically across all 2^J frequency packets
    assert abs(band_var_sum - in_var) / in_var < 0.02


def test_non_orthogonal_wavelet_rejected() -> None:
    with pytest.raises(ValueError, match="not orthogonal"):
        get_modwt_filters("bior1.3")


def test_wavelet_energy_ratios_sum_to_one() -> None:
    rng = np.random.default_rng(1)
    x = rng.normal(size=200)
    bands = causal_modwpt_1d(x, wavelet="db2", level=2, mask_warmup=True)
    ratios = compute_wavelet_energy_ratios(bands, window=15)
    valid = ratios[np.all(np.isfinite(ratios), axis=1)]
    assert len(valid) > 100
    np.testing.assert_allclose(valid.sum(axis=1), 1.0, atol=1e-6)
    assert np.all((valid >= 0.0) & (valid <= 1.0))


def test_modwpt_warmup_mask_and_leading_nan_handling() -> None:
    x = np.arange(100, dtype=np.float64)
    x[:10] = np.nan
    bands = causal_modwpt_1d(x, wavelet="db2", level=2, mask_warmup=True)
    w = modwpt_warmup("db2", 2)  # (4-1)*(4-1) = 9
    assert np.all(np.isnan(bands[: 10 + w]))
    assert np.all(np.isfinite(bands[10 + w :]))
