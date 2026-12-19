"""Differentiable strictly causal Learnable MODWPT filter bank (PyTorch).

Initialized from an exact orthogonal PyWavelets conjugate mirror filter pair (h, g)
and fine-tuned end-to-end with an orthogonality & energy conservation regularizer.

Strict causality guarantee:
  For input sequence x[:, t, c], every dilated tap reads ONLY x[:, t - l * 2^{j-1}, c]
  with left-only edge padding. Future timesteps t+1..T can NEVER influence output at t.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from wpd_transformer.wavelets import get_modwt_filters


class LearnableCausalMODWPT(nn.Module):
    """End-to-end trainable strictly causal sequency-ordered MODWPT layer."""

    def __init__(self, wavelet: str = "db2", level: int = 3, reg_weight: float = 0.05) -> None:
        super().__init__()
        h_np, g_np = get_modwt_filters(wavelet)
        self.wavelet = wavelet
        self.level = int(level)
        self.filter_len = len(h_np)
        self.reg_weight = float(reg_weight)
        self.n_bands = 2**self.level

        # Store filter coefficients as learnable 1D parameters of shape (L,)
        self.h = nn.Parameter(torch.tensor(h_np, dtype=torch.float32))
        self.g = nn.Parameter(torch.tensor(g_np, dtype=torch.float32))

    def _causal_atrous_conv(self, x: torch.Tensor, filt: torch.Tensor, dilation: int) -> torch.Tensor:
        """Apply strictly causal dilated FIR filter along dim=1 of x (B, T, C)."""
        pad = (self.filter_len - 1) * dilation
        if pad == 0:
            return x * filt[0]
        # Left-only replicate pad: never sees future elements
        b, t, c = x.shape
        left_pad = x[:, :1, :].expand(b, pad, c)
        xp = torch.cat([left_pad, x], dim=1)  # (B, T + pad, C)

        # Accumulate causal taps: xp[:, pad + t - l*dilation] == original x[t - l*dilation]
        out = torch.zeros_like(x)
        for l in range(self.filter_len):
            lag = l * dilation
            start = pad - lag
            end = start + t
            out = out + filt[l] * xp[:, start:end, :]
        return out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Decompose ``(B, T, C)`` into strictly causal ``(B, T, C, 2**level)`` packets."""
        packets = [x]
        for j in range(1, self.level + 1):
            dilation = 2 ** (j - 1)
            next_packets = []
            for n, parent in enumerate(packets):
                if n % 2 == 0:
                    low_c = self._causal_atrous_conv(parent, self.h, dilation)
                    high_c = self._causal_atrous_conv(parent, self.g, dilation)
                else:
                    # Sequency (Gray-code) swap preserves monotonic frequency ordering
                    low_c = self._causal_atrous_conv(parent, self.g, dilation)
                    high_c = self._causal_atrous_conv(parent, self.h, dilation)
                next_packets.append(low_c)
                next_packets.append(high_c)
            packets = next_packets
        return torch.stack(packets, dim=-1)

    def orthogonality_loss(self) -> torch.Tensor:
        """Soft QMF / Parseval energy regularization keeping learned filters wavelet-like."""
        h, g = self.h, self.g
        # Scaling filter sum -> 1, wavelet sum -> 0, squared norms -> 0.5
        l_sum = (h.sum() - 1.0) ** 2 + g.sum() ** 2
        l_norm = (torch.sum(h * h) - 0.5) ** 2 + (torch.sum(g * g) - 0.5) ** 2
        # Orthogonality between h and g at lag 0 and even shifts
        l_orth = torch.sum(h * g) ** 2
        if self.filter_len >= 4:
            for shift in range(2, self.filter_len, 2):
                l_orth = l_orth + (torch.sum(h[shift:] * h[:-shift])) ** 2
                l_orth = l_orth + (torch.sum(g[shift:] * g[:-shift])) ** 2
                l_orth = l_orth + (torch.sum(h[shift:] * g[:-shift])) ** 2
        return self.reg_weight * (l_sum + l_norm + l_orth)
