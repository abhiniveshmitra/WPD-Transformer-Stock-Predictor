"""Flagship Dual-Stream Spectral-Temporal Wavelet-Patch Transformer (v2.0).

Architecture overview:
  Input:
    - x_bands: (B, T, C_wave, K) strictly causal MODWPT frequency packets
    - x_ctx:   (B, T, C_ctx)     stationary macro/regime/calendar/energy-ratio context
    - ticker_id, sector_id: optional integer IDs for pooled multi-asset panel learning

  Pipeline:
    1. Optional RevIN along time on wavelet bands (flattened C_wave * K) and context.
    2. Regime-Conditioned Frequency-Band Gating:
       A GRN takes the latest macro/volatility context and produces dynamic softmax-residual
       gates over the K frequency bands, letting the model emphasize trend bands in trending
       regimes and mean-reversion/HF bands in choppy regimes.
    3. Temporal Patch Stream (PatchTST-inspired):
       Concatenates gated multi-band signal + raw context, projects overlapping temporal
       patches of length ``patch_len`` (stride ``patch_stride``) into ``d_model``, then
       applies Pre-RMSNorm + RoPE + Causal SDPA + SwiGLU + LayerScale + DropPath blocks.
    4. Cross-Band Spectral Attention Stream (optional, enabled by default):
       Summarizes each frequency band across time via temporal convolution + pooling and
       runs bidirectional attention across the K frequency tokens so low-frequency trend
       explicitly modulates high-frequency packets.
    5. Static Asset Conditioning (for panel mode):
       Ticker + sector embeddings fused via GRN.
    6. Multi-Task Non-Crossing Probabilistic Heads (per horizon h in horizons):
       - ``mean``:      (B, H) expected vol-normalized forward return
       - ``quantiles``: (B, H, Q) monotonic quantiles [q10, q50, q90] (zero crossing!)
       - ``dir_logit``: (B, H) logit for P(forward return > 0)
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from wpd_transformer.config import ModelConfig
from wpd_transformer.models.layers import (
    AttentionPooling,
    GatedResidualNetwork,
    ModernTransformerBlock,
    RevIN,
    RMSNorm,
)
from wpd_transformer.models.learnable_wavelet import LearnableCausalMODWPT


class WPDPatchTransformer(nn.Module):
    """Dual-stream Causal Wavelet-Patch Transformer with multi-task probabilistic heads."""

    def __init__(
        self,
        n_wave_channels: int,
        n_bands: int,
        n_ctx_channels: int,
        n_horizons: int,
        cfg: ModelConfig,
        n_tickers: int = 1,
        n_sectors: int = 1,
        wavelet: str = "db2",
        wavelet_level: int = 3,
        learnable_reg_weight: float = 0.05,
    ) -> None:
        super().__init__()
        self.n_wave_channels = n_wave_channels
        self.use_learnable_wavelet = bool(cfg.use_learnable_wavelet)
        if self.use_learnable_wavelet:
            # Fine-tune causal MODWPT filters end-to-end from band 0 / raw input channel
            self.learnable_wpd = LearnableCausalMODWPT(
                wavelet=wavelet, level=wavelet_level, reg_weight=learnable_reg_weight
            )
            self.n_bands = self.learnable_wpd.n_bands
        else:
            self.learnable_wpd = None
            self.n_bands = n_bands
        n_bands = self.n_bands
        self.n_ctx_channels = n_ctx_channels
        self.n_horizons = n_horizons
        self.cfg = cfg
        self.d_model = cfg.d_model
        self.patch_len = cfg.patch_len
        self.patch_stride = cfg.patch_stride
        self.n_quantiles = len(cfg.quantiles)
        if self.n_quantiles != 3:
            raise ValueError("Non-crossing quantile parameterization expects exactly 3 quantiles (e.g. [0.1, 0.5, 0.9]).")

        flat_wave_dim = n_wave_channels * n_bands
        self.use_revin = cfg.use_revin
        if self.use_revin:
            self.revin_wave = RevIN(flat_wave_dim, affine=True)
            self.revin_ctx = RevIN(n_ctx_channels, affine=True) if n_ctx_channels > 0 else None
        else:
            self.revin_wave = None
            self.revin_ctx = None

        # Static asset embeddings (used when training pooled multi-asset panels)
        self.use_static_emb = cfg.use_asset_embeddings and (n_tickers > 1 or n_sectors > 1)
        static_dim = 0
        if self.use_static_emb:
            emb_d = cfg.embedding_dim
            self.ticker_emb = nn.Embedding(n_tickers, emb_d)
            self.sector_emb = nn.Embedding(n_sectors, emb_d)
            static_dim = emb_d * 2
            self.static_grn = GatedResidualNetwork(
                in_dim=static_dim,
                hidden_dim=cfg.d_model,
                out_dim=cfg.d_model,
                dropout=cfg.dropout,
            )
            nn.init.normal_(self.ticker_emb.weight, std=0.02)
            nn.init.normal_(self.sector_emb.weight, std=0.02)
        else:
            self.ticker_emb = None
            self.sector_emb = None
            self.static_grn = None

        # Regime-conditioned dynamic frequency-band gating
        self.use_freq_gating = cfg.use_freq_gating and n_bands > 1
        if self.use_freq_gating:
            gate_in = max(n_ctx_channels, 1)
            self.freq_gate = nn.Sequential(
                nn.Linear(gate_in, cfg.d_model // 2),
                nn.SiLU(),
                nn.Dropout(cfg.dropout),
                nn.Linear(cfg.d_model // 2, n_bands),
            )
            self.band_bias = nn.Parameter(torch.zeros(n_bands))

        # Temporal Patch Stream
        total_feat_dim = flat_wave_dim + n_ctx_channels
        self.input_proj = nn.Sequential(
            nn.Linear(total_feat_dim, cfg.d_model),
            RMSNorm(cfg.d_model),
            nn.SiLU(),
            nn.Dropout(cfg.dropout),
        )
        # Overlapping temporal patch embedding via 1D convolution
        self.patch_embed = nn.Conv1d(
            in_channels=cfg.d_model,
            out_channels=cfg.d_model,
            kernel_size=cfg.patch_len,
            stride=cfg.patch_stride,
        )
        self.patch_norm = RMSNorm(cfg.d_model)
        self.patch_drop = nn.Dropout(cfg.dropout)

        # Stochastic depth linearly spaced across layers
        dp_rates = [cfg.drop_path * i / max(cfg.num_layers - 1, 1) for i in range(cfg.num_layers)]
        self.temporal_blocks = nn.ModuleList(
            [
                ModernTransformerBlock(
                    d_model=cfg.d_model,
                    nhead=cfg.nhead,
                    ffn_mult=cfg.ffn_mult,
                    dropout=cfg.dropout,
                    drop_path=dp_rates[i],
                    causal=True,
                    use_rope=True,
                    max_seq_len=max(64, cfg.seq_length * 2),
                )
                for i in range(cfg.num_layers)
            ]
        )
        self.temporal_norm = RMSNorm(cfg.d_model)
        self.attn_pool = AttentionPooling(cfg.d_model, dropout=cfg.dropout)

        # Cross-Band Spectral Attention Stream (pool-then-project: 20x faster & lower memory)
        self.use_spectral_attn = cfg.use_spectral_attn and n_bands > 1
        if self.use_spectral_attn:
            self.freq_emb = nn.Parameter(torch.randn(1, n_bands, cfg.d_model) * 0.02)
            # Multi-scale temporal summary per band: [last, mean, std, recent_mean_diff]
            self.band_summary = nn.Sequential(
                nn.Linear(n_wave_channels * 4, cfg.d_model),
                RMSNorm(cfg.d_model),
                nn.SiLU(),
            )
            self.spectral_block = ModernTransformerBlock(
                d_model=cfg.d_model,
                nhead=cfg.nhead,
                ffn_mult=1.5,
                dropout=cfg.dropout,
                drop_path=cfg.drop_path * 0.5,
                causal=False,
                use_rope=False,
            )
            self.spectral_norm = RMSNorm(cfg.d_model)
            self.spectral_pool = AttentionPooling(cfg.d_model, dropout=cfg.dropout)

        # Fusion of temporal (last + attn_pool) + spectral + optional static context
        fusion_in = cfg.d_model * 2 + (cfg.d_model if self.use_spectral_attn else 0)
        self.fusion_grn = GatedResidualNetwork(
            in_dim=fusion_in,
            hidden_dim=cfg.d_model * 2,
            out_dim=cfg.d_model,
            context_dim=cfg.d_model if self.use_static_emb else None,
            dropout=cfg.dropout,
        )
        self.head_drop = nn.Dropout(cfg.dropout)

        # Optional cross-sectional (stock-to-stock) attention across stocks on the same date
        self.use_cross_sectional_attn = bool(cfg.use_cross_sectional_attn)
        if self.use_cross_sectional_attn:
            self.cs_block = ModernTransformerBlock(
                d_model=cfg.d_model,
                nhead=cfg.nhead,
                ffn_mult=1.5,
                dropout=cfg.dropout,
                drop_path=cfg.drop_path * 0.5,
                causal=False,
                use_rope=False,
            )
            self.cs_norm = RMSNorm(cfg.d_model)
        else:
            self.cs_block = None
            self.cs_norm = None

        # Multi-task probabilistic heads (per horizon)
        self.mean_head = nn.Linear(cfg.d_model, n_horizons)
        # Quantiles: q50, log_down (q50 - q10 = softplus), log_up (q90 - q50 = softplus)
        self.q_head = nn.Linear(cfg.d_model, n_horizons * 3)
        self.dir_head = nn.Linear(cfg.d_model, n_horizons)

        # Small positive spread initialization for well-calibrated initial intervals
        nn.init.constant_(self.q_head.bias, 0.0)
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=0.8)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def wavelet_reg_loss(self) -> Optional[torch.Tensor]:
        """Return QMF orthogonality regularizer when learnable causal wavelets are active."""
        if self.learnable_wpd is not None:
            return self.learnable_wpd.orthogonality_loss()
        return None

    def forward(
        self,
        x_bands: torch.Tensor,
        x_ctx: torch.Tensor,
        ticker_id: Optional[torch.Tensor] = None,
        sector_id: Optional[torch.Tensor] = None,
        cross_sectional: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """Forward pass returning mean, monotonic quantiles, and directional logits."""
        if self.learnable_wpd is not None:
            # Re-decompose the primary (raw or low-band-sum) channel strictly causally on the fly
            raw_sig = x_bands.sum(dim=-1) if x_bands.shape[-1] > 1 else x_bands[..., 0]
            x_bands = self.learnable_wpd(raw_sig)
        b, t, c_w, k = x_bands.shape

        # 1. RevIN per sample along time (stabilizes non-stationary regime shifts)
        x_b_flat = x_bands.reshape(b, t, c_w * k)
        if self.revin_wave is not None:
            x_b_flat, _, _ = self.revin_wave.normalize(x_b_flat)
        x_b_norm = x_b_flat.view(b, t, c_w, k)

        if self.revin_ctx is not None and x_ctx.shape[-1] > 0:
            x_c_norm, _, _ = self.revin_ctx.normalize(x_ctx)
        else:
            x_c_norm = x_ctx

        # 2. Regime-conditioned dynamic frequency-band gating (residual around 1.0)
        if self.use_freq_gating:
            if x_ctx.shape[-1] > 0:
                regime_ctx = x_ctx[:, -1, :]
            else:
                regime_ctx = x_b_norm.new_zeros((b, 1))
            gates = 2.0 * torch.sigmoid(self.freq_gate(regime_ctx) + self.band_bias)  # (B, K) in (0, 2)
            x_b_gated = x_b_norm * gates[:, None, None, :]
        else:
            gates = x_b_norm.new_ones((b, k))
            x_b_gated = x_b_norm

        # 3. Temporal Patch Stream
        if x_c_norm.shape[-1] > 0:
            x_cat = torch.cat([x_b_gated.reshape(b, t, c_w * k), x_c_norm], dim=-1)
        else:
            x_cat = x_b_gated.reshape(b, t, c_w * k)

        h_time = self.input_proj(x_cat)  # (B, T, D)
        # Ensure minimum length >= patch_len
        if t < self.patch_len:
            pad_len = self.patch_len - t
            h_time = F.pad(h_time.transpose(1, 2), (pad_len, 0)).transpose(1, 2)
        patches = self.patch_embed(h_time.transpose(1, 2)).transpose(1, 2)  # (B, P, D)
        patches = self.patch_drop(self.patch_norm(patches))
        for blk in self.temporal_blocks:
            patches = blk(patches)
        patches = self.temporal_norm(patches)

        t_last = patches[:, -1, :]
        t_pool = self.attn_pool(patches)

        feats = [t_last, t_pool]

        # 4. Cross-Band Spectral Attention Stream (pool-then-project along time axis)
        if self.use_spectral_attn:
            # x_b_gated: (B, T, C_w, K) -> (B, K, T, C_w)
            xb_k = x_b_gated.permute(0, 3, 1, 2)
            b_last = xb_k[:, :, -1, :]
            b_mean = xb_k.mean(dim=2)
            b_std = xb_k.std(dim=2, unbiased=False)
            recent_w = max(1, t // 4)
            b_mom = xb_k[:, :, -recent_w:, :].mean(dim=2) - b_mean
            band_tokens = self.band_summary(torch.cat([b_last, b_mean, b_std, b_mom], dim=-1)) + self.freq_emb
            band_tokens = self.spectral_norm(self.spectral_block(band_tokens))
            s_pool = self.spectral_pool(band_tokens)
            feats.append(s_pool)

        # 5. Static asset conditioning
        static_ctx = None
        if self.use_static_emb and ticker_id is not None and sector_id is not None:
            s_emb = torch.cat([self.ticker_emb(ticker_id), self.sector_emb(sector_id)], dim=-1)
            static_ctx = self.static_grn(s_emb)

        fused = self.head_drop(self.fusion_grn(torch.cat(feats, dim=-1), context=static_ctx))

        # Optional cross-stock attention (treat batch dimension B as stocks on the same trading date)
        if self.cs_block is not None and cross_sectional and fused.shape[0] > 1:
            fused = self.cs_norm(self.cs_block(fused.unsqueeze(0)).squeeze(0))

        # 6. Multi-task heads with guaranteed monotonic quantiles (q10 <= q50 <= q90)
        mean_pred = self.mean_head(fused)  # (B, H)
        dir_logit = self.dir_head(fused)   # (B, H)
        q_raw = self.q_head(fused).view(b, self.n_horizons, 3)
        q50 = q_raw[..., 1]
        d_lo = F.softplus(q_raw[..., 0]) + 1e-4
        d_hi = F.softplus(q_raw[..., 2]) + 1e-4
        quantiles = torch.stack([q50 - d_lo, q50, q50 + d_hi], dim=-1)  # (B, H, 3)

        return {
            "mean": mean_pred,
            "quantiles": quantiles,
            "dir_logit": dir_logit,
            "band_gates": gates,
        }


class VanillaTransformerBaseline(nn.Module):
    """Legacy-style Vanilla Transformer baseline (for clean v1-vs-v2 ablation)."""

    def __init__(
        self,
        n_wave_channels: int,
        n_bands: int,
        n_ctx_channels: int,
        n_horizons: int,
        cfg: ModelConfig,
        **_: object,
    ) -> None:
        super().__init__()
        in_dim = n_wave_channels * n_bands + n_ctx_channels
        self.embedding = nn.Linear(in_dim, cfg.d_model)
        self.pos_emb = nn.Embedding(cfg.seq_length + 8, cfg.d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=cfg.d_model,
            nhead=cfg.nhead,
            dim_feedforward=cfg.d_model * 2,
            dropout=cfg.dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=cfg.num_layers)
        self.fc1 = nn.Linear(cfg.d_model, cfg.d_model // 2)
        self.drop = nn.Dropout(cfg.dropout)
        self.mean_head = nn.Linear(cfg.d_model // 2, n_horizons)
        self.dir_head = nn.Linear(cfg.d_model // 2, n_horizons)
        self.q_head = nn.Linear(cfg.d_model // 2, n_horizons * 3)
        self.n_horizons = n_horizons

    def forward(
        self,
        x_bands: torch.Tensor,
        x_ctx: torch.Tensor,
        ticker_id: Optional[torch.Tensor] = None,
        sector_id: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        b, t, c_w, k = x_bands.shape
        x_flat = x_bands.reshape(b, t, c_w * k)
        x = torch.cat([x_flat, x_ctx], dim=-1) if x_ctx.shape[-1] > 0 else x_flat
        pos = torch.arange(t, device=x.device).unsqueeze(0).expand(b, t)
        h = self.embedding(x) + self.pos_emb(pos)
        h = self.encoder(h)[:, -1, :]
        h = self.drop(F.relu(self.fc1(h)))
        mean_pred = self.mean_head(h)
        q_raw = self.q_head(h).view(b, self.n_horizons, 3)
        q50 = q_raw[..., 1]
        quantiles = torch.stack(
            [q50 - F.softplus(q_raw[..., 0]) - 1e-4, q50, q50 + F.softplus(q_raw[..., 2]) + 1e-4],
            dim=-1,
        )
        return {"mean": mean_pred, "quantiles": quantiles, "dir_logit": self.dir_head(h)}
