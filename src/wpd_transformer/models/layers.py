"""Modern Transformer & spectral-temporal building blocks.

Includes:
  - RevIN (Reversible Instance Normalization, Kim et al., ICLR 2022)
  - RMSNorm (Zhang & Sennrich, 2019)
  - SwiGLU Feed-Forward Network (Shazeer, 2020)
  - RoPE (Rotary Position Embeddings, Su et al., 2021)
  - DropPath (Stochastic Depth)
  - Gated Residual Network (GRN, Temporal Fusion Transformer, Lim et al., 2021)
  - Causal Multi-Head Self-Attention using PyTorch 2.x SDPA (Flash/native kernel)
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = x.float().pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * rms).type_as(x) * self.weight


class RevIN(nn.Module):
    """Reversible Instance Normalization along the temporal dimension (dim=1)."""

    def __init__(self, num_features: int, eps: float = 1e-5, affine: bool = True) -> None:
        super().__init__()
        self.eps = eps
        self.affine = affine
        if affine:
            self.weight = nn.Parameter(torch.ones(1, 1, num_features))
            self.bias = nn.Parameter(torch.zeros(1, 1, num_features))
        else:
            self.register_parameter("weight", None)
            self.register_parameter("bias", None)

    def normalize(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Normalize tensor of shape (B, T, F) and return (x_norm, mean, std)."""
        mean = x.mean(dim=1, keepdim=True)
        var = x.var(dim=1, keepdim=True, unbiased=False)
        std = torch.sqrt(var + self.eps)
        x_norm = (x - mean) / std
        if self.affine:
            x_norm = x_norm * self.weight + self.bias
        return x_norm, mean, std

    def denormalize(self, x_norm: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
        """Invert normalization (useful for reconstruction or forecasting heads)."""
        out = x_norm
        if self.affine:
            out = (out - self.bias) / (self.weight + self.eps)
        return out * std + mean


class DropPath(nn.Module):
    """Stochastic Depth per sample."""

    def __init__(self, drop_prob: float = 0.0) -> None:
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob <= 0.0 or not self.training:
            return x
        keep = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask = x.new_empty(shape).bernoulli_(keep).div_(keep)
        return x * mask


class SwiGLU(nn.Module):
    """SwiGLU gated feed-forward block."""

    def __init__(self, d_model: int, hidden_dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.w_gate_up = nn.Linear(d_model, hidden_dim * 2, bias=False)
        self.w_down = nn.Linear(hidden_dim, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.w_gate_up(x).chunk(2, dim=-1)
        h = F.silu(gate) * up
        h = self.dropout(h)
        return self.w_down(h)


class RotaryEmbedding(nn.Module):
    """Rotary Position Embedding (RoPE) for temporal self-attention."""

    def __init__(self, head_dim: int, max_seq_len: int = 512, base: float = 10000.0) -> None:
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError(f"RoPE requires even head_dim, got {head_dim}")
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._build_cache(max_seq_len)

    def _build_cache(self, seq_len: int) -> None:
        t = torch.arange(seq_len, device=self.inv_freq.device, dtype=self.inv_freq.dtype)
        freqs = torch.outer(t, self.inv_freq)  # (T, D/2)
        emb = torch.cat([freqs, freqs], dim=-1)  # (T, D)
        self.register_buffer("cos_cached", emb.cos()[None, None, :, :], persistent=False)
        self.register_buffer("sin_cached", emb.sin()[None, None, :, :], persistent=False)

    def forward(self, seq_len: int, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        if seq_len > self.cos_cached.shape[2]:
            self._build_cache(seq_len)
        return self.cos_cached[:, :, :seq_len, :].to(dtype), self.sin_cached[:, :, :seq_len, :].to(dtype)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply RoPE to query/key tensor of shape (B, H, T, D)."""
    d2 = x.shape[-1] // 2
    x1, x2 = x[..., :d2], x[..., d2:]
    rotated = torch.cat([-x2, x1], dim=-1)
    return x * cos + rotated * sin


class ModernTransformerBlock(nn.Module):
    """Pre-RMSNorm Transformer block with RoPE, SDPA, SwiGLU, LayerScale, and DropPath."""

    def __init__(
        self,
        d_model: int,
        nhead: int,
        ffn_mult: float = 2.0,
        dropout: float = 0.2,
        drop_path: float = 0.1,
        causal: bool = True,
        use_rope: bool = True,
        max_seq_len: int = 256,
        layerscale_init: float = 1e-2,
    ) -> None:
        super().__init__()
        if d_model % nhead != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by nhead ({nhead})")
        self.d_model = d_model
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.causal = causal
        self.use_rope = use_rope
        self.dropout_p = dropout

        self.norm1 = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.resid_drop = nn.Dropout(dropout)
        self.gamma1 = nn.Parameter(torch.full((d_model,), layerscale_init))

        self.rope = RotaryEmbedding(self.head_dim, max_seq_len=max_seq_len) if use_rope else None

        self.norm2 = RMSNorm(d_model)
        hidden = max(d_model, int(round(d_model * ffn_mult * 2 / 3 / 8)) * 8)
        if hidden < d_model:
            hidden = d_model
        self.ffn = SwiGLU(d_model, hidden_dim=hidden, dropout=dropout)
        self.gamma2 = nn.Parameter(torch.full((d_model,), layerscale_init))
        self.drop_path = DropPath(drop_path)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(b, t, 3, self.nhead, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        if self.rope is not None:
            cos, sin = self.rope(t, q.dtype)
            q = apply_rope(q, cos, sin)
            k = apply_rope(k, cos, sin)
        attn_drop = self.dropout_p if self.training else 0.0
        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=None, dropout_p=attn_drop, is_causal=self.causal
        )
        out = out.transpose(1, 2).contiguous().view(b, t, d)
        out = self.resid_drop(self.proj(out))
        x = x + self.drop_path(self.gamma1 * out)

        x = x + self.drop_path(self.gamma2 * self.ffn(self.norm2(x)))
        return x


class GatedResidualNetwork(nn.Module):
    """TFT-style Gated Residual Network (GRN) with optional static context conditioning."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        out_dim: Optional[int] = None,
        context_dim: Optional[int] = None,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        out_dim = out_dim or in_dim
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.ctx_proj = nn.Linear(context_dim, hidden_dim, bias=False) if context_dim else None
        self.fc2 = nn.Linear(hidden_dim, out_dim * 2)  # GLU gate
        self.dropout = nn.Dropout(dropout)
        self.skip = nn.Identity() if in_dim == out_dim else nn.Linear(in_dim, out_dim)
        self.norm = RMSNorm(out_dim)

    def forward(self, x: torch.Tensor, context: Optional[torch.Tensor] = None) -> torch.Tensor:
        h = self.fc1(x)
        if self.ctx_proj is not None and context is not None:
            h = h + self.ctx_proj(context)
        h = F.elu(h)
        h = self.dropout(h)
        a, b = self.fc2(h).chunk(2, dim=-1)
        gated = a * torch.sigmoid(b)
        return self.norm(self.skip(x) + gated)


class AttentionPooling(nn.Module):
    """Learnable query attention pooling over a sequence (B, T, D) -> (B, D)."""

    def __init__(self, d_model: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.scorer = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.Tanh(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weights = F.softmax(self.scorer(x), dim=1)  # (B, T, 1)
        return torch.sum(weights * x, dim=1)
