"""Unit tests for RevIN, WPDPatchTransformer, VanillaTransformerBaseline, losses, and EMA."""

from __future__ import annotations

import pytest
import torch

from wpd_transformer.config import ModelConfig, TrainingConfig
from wpd_transformer.losses import FinancialMultiTaskLoss, pearson_ic_loss
from wpd_transformer.models import VanillaTransformerBaseline, WPDPatchTransformer
from wpd_transformer.models.layers import RevIN, apply_rope, RotaryEmbedding
from wpd_transformer.train import ModelEMA


def test_revin_exact_invertibility() -> None:
    torch.manual_seed(0)
    x = torch.randn(4, 32, 8) * 5.0 + 3.0
    revin = RevIN(num_features=8, affine=True)
    with torch.no_grad():
        revin.weight.copy_(torch.rand(1, 1, 8) + 0.5)
        revin.bias.copy_(torch.randn(1, 1, 8))
    x_norm, mean, std = revin.normalize(x)
    x_rec = revin.denormalize(x_norm, mean, std)
    torch.testing.assert_close(x_rec, x, rtol=1e-4, atol=1e-4)


def test_rope_preserves_norm() -> None:
    rope = RotaryEmbedding(head_dim=16, max_seq_len=64)
    q = torch.randn(2, 4, 20, 16)
    cos, sin = rope(20, q.dtype)
    qr = apply_rope(q, cos, sin)
    torch.testing.assert_close(qr.norm(dim=-1), q.norm(dim=-1), rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("use_revin", [True, False])
@pytest.mark.parametrize("use_spectral_attn", [True, False])
@pytest.mark.parametrize("use_freq_gating", [True, False])
@pytest.mark.parametrize("n_tickers", [1, 10])
def test_wpd_patch_transformer_shapes_monotonic_quantiles_and_grads(
    use_revin: bool,
    use_spectral_attn: bool,
    use_freq_gating: bool,
    n_tickers: int,
) -> None:
    cfg = ModelConfig(
        seq_length=32,
        patch_len=8,
        patch_stride=4,
        d_model=32,
        nhead=4,
        num_layers=2,
        dropout=0.1,
        use_revin=use_revin,
        use_spectral_attn=use_spectral_attn,
        use_freq_gating=use_freq_gating,
        use_asset_embeddings=n_tickers > 1,
    )
    model = WPDPatchTransformer(
        n_wave_channels=6,
        n_bands=4,
        n_ctx_channels=5,
        n_horizons=3,
        cfg=cfg,
        n_tickers=n_tickers,
        n_sectors=min(n_tickers, 3),
    )
    xb = torch.randn(8, 32, 6, 4)
    xc = torch.randn(8, 32, 5)
    y = torch.randn(8, 3)
    tid = torch.randint(0, n_tickers, (8,))
    sid = torch.randint(0, min(n_tickers, 3), (8,))

    out = model(xb, xc, ticker_id=tid, sector_id=sid)
    assert out["mean"].shape == (8, 3)
    assert out["quantiles"].shape == (8, 3, 3)
    assert out["dir_logit"].shape == (8, 3)
    # Guaranteed zero quantile crossing
    q = out["quantiles"]
    assert torch.all(q[..., 0] <= q[..., 1])
    assert torch.all(q[..., 1] <= q[..., 2])
    assert torch.all((out["band_gates"] > 0.0) & (out["band_gates"] < 2.0))

    loss_fn = FinancialMultiTaskLoss(TrainingConfig(), n_horizons=3, primary_horizon_idx=1)
    loss, parts = loss_fn(out, y)
    assert torch.isfinite(loss)
    assert set(parts.keys()) == {"total", "huber", "ic", "pinball", "dir"}
    loss.backward()
    grad_norm = sum(float(p.grad.abs().sum()) for p in model.parameters() if p.grad is not None)
    assert grad_norm > 0.0


def test_vanilla_transformer_baseline_runs() -> None:
    cfg = ModelConfig(seq_length=32, d_model=32, nhead=4, num_layers=1)
    model = VanillaTransformerBaseline(6, 4, 5, 3, cfg)
    out = model(torch.randn(4, 32, 6, 4), torch.randn(4, 32, 5))
    assert out["mean"].shape == (4, 3)
    assert out["quantiles"].shape == (4, 3, 3)


def test_pearson_ic_loss_edge_cases() -> None:
    # Small batch returns 0 cleanly
    assert float(pearson_ic_loss(torch.randn(2, 1), torch.randn(2, 1))) == 0.0
    # Perfect positive correlation -> 0 loss
    x = torch.linspace(-1.0, 1.0, 20).unsqueeze(1)
    assert float(pearson_ic_loss(x, 2.0 * x + 5.0)) < 1e-4
    # Constant tensor returns 0 cleanly (no NaN)
    assert float(pearson_ic_loss(torch.zeros(20, 1), x)) == 0.0


def test_model_ema_updates_weights() -> None:
    lin = torch.nn.Linear(4, 2)
    ema = ModelEMA(lin, decay=0.5)
    with torch.no_grad():
        lin.weight.add_(2.0)
    ema.update(lin)
    assert torch.allclose(ema.shadow["weight"], lin.weight - 1.0, atol=1e-6)
