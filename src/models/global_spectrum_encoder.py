"""全局谱图表征编码器。

只从原始 MS/MS 峰和目标分子式编码，返回全谱向量 ``g_S`` 和逐峰
向量 ``h_k``。实验字段仅由训练脚本作为辅助监督标签使用，不作为本模块输入。
此模块不读取碎片注释、候选映射或母体连接图。
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.datasets.condition_vocab import NUM_ADDUCT_CLASSES
from src.models.layers import MLP


class SpectraTransformerLayer(nn.Module):
    """支持掩码的谱图自注意力交互层。"""

    def __init__(self, hidden_dim: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.qkv = nn.Linear(hidden_dim, hidden_dim * 3)
        self.out = nn.Linear(hidden_dim, hidden_dim)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.mlp = MLP([hidden_dim, hidden_dim * 2, hidden_dim])
        self.dropout = dropout

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: torch.Tensor,
        valid_mask: torch.Tensor,
        relation_bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bs, seq_len, d = x.shape
        qkv = self.qkv(x).reshape(bs, seq_len, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)  # (bs, h, seq, d_h)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        attn = (q @ k.transpose(-1, -2)) / math.sqrt(self.head_dim)
        if relation_bias is not None:
            attn = attn + relation_bias.to(attn.dtype)
        attn = attn.masked_fill(attn_mask, float("-inf"))
        attn = F.softmax(attn, dim=-1)
        out = attn @ v  # (bs, h, seq, d_h)
        out = out.transpose(1, 2).reshape(bs, seq_len, d)
        out = self.out(out)

        x = self.norm1(x + F.dropout(out, p=self.dropout, training=self.training))
        x = x * valid_mask.unsqueeze(-1).float()
        x = self.norm2(x + F.dropout(self.mlp(x), p=self.dropout, training=self.training))
        return x * valid_mask.unsqueeze(-1).float()


class LogFrequencyMassEmbedding(nn.Module):
    """连续质量的宽频 Fourier 表示，同时保留 Da 级和小数位信息。"""

    def __init__(self, dim: int):
        super().__init__()
        if dim % 2:
            raise ValueError("质量嵌入维度必须为偶数")
        self.register_buffer("frequency", 2 * math.pi * torch.logspace(-3, 2, dim // 2))

    def forward(self, mass: torch.Tensor) -> torch.Tensor:
        phase = mass.unsqueeze(-1) * self.frequency
        return torch.cat([phase.sin(), phase.cos()], dim=-1)


class GlobalSpectrumEncoder(nn.Module):
    """仅从 MS/MS 峰和分子式生成全谱及逐峰表征。

    ``forward`` 返回顺序为 ``(h_k, g_S)``。辅助投影仅用于本编码器训练，
    实验条件只作为训练期辅助预测目标，不作为 ``forward`` 输入。
    """

    def __init__(self, hidden_dim: int = 256, num_layers: int = 4,
                 num_heads: int = 4, dropout: float = 0.1,
                 formula_dim: int = 120, mass_bins: int = 2049):
        super().__init__()
        if hidden_dim % num_heads:
            raise ValueError("hidden_dim 必须能被 num_heads 整除")
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.mass_bins = mass_bins
        self.mass_emb = LogFrequencyMassEmbedding(64)
        self.diff_emb = LogFrequencyMassEmbedding(32)
        self.peak_proj = nn.Sequential(
            nn.Linear(64 + 3, hidden_dim), nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.formula_proj = nn.Sequential(
            nn.Linear(formula_dim, hidden_dim), nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.cls = nn.Parameter(torch.randn(1, 1, hidden_dim) * 0.02)
        self.mask_token = nn.Parameter(torch.randn(1, 1, hidden_dim) * 0.02)
        self.relative_proj = nn.Linear(32, num_heads, bias=False)
        self.layers = nn.ModuleList(
            SpectraTransformerLayer(hidden_dim, num_heads, dropout)
            for _ in range(num_layers)
        )
        self.norm = nn.LayerNorm(hidden_dim)
        self.global_head = nn.Linear(hidden_dim, hidden_dim)
        self.context_norm = nn.LayerNorm(hidden_dim)
        self.peak_head = nn.Linear(hidden_dim, hidden_dim)
        self.mask_mass_head = nn.Linear(hidden_dim, mass_bins)
        self.mask_intensity_head = nn.Linear(hidden_dim, 1)
        # Privileged experimental metadata is predicted only as an auxiliary
        # training target. These heads are not inputs to the representation.
        self.aux_instrument_head = nn.Linear(hidden_dim, 4)
        self.aux_ion_mode_head = nn.Linear(hidden_dim, 3)
        self.aux_adduct_head = nn.Linear(hidden_dim, NUM_ADDUCT_CLASSES)
        self.aux_energy_head = nn.Linear(hidden_dim, 6)
        self.aux_precursor_head = nn.Linear(hidden_dim, 5)

    def forward(self, S: torch.Tensor, peak_mask: torch.Tensor,
                formula: torch.Tensor, *, masked_peaks: torch.Tensor | None = None,
                return_aux: bool = False, return_mask: bool = False,
                return_metadata_aux: bool = False):
        """输入 ``S=(B,K,2)`` 的 m/z/强度及分子式，返回 ``h_k`` 和 ``g_S``。

        实验条件不作为输入；``return_metadata_aux`` 仅用于训练期辅助标签。
        """
        batch, count, _ = S.shape
        peak_mask = peak_mask.bool()
        masked = (masked_peaks.bool() & peak_mask) if masked_peaks is not None else torch.zeros_like(peak_mask)
        mz = S[..., 0]
        intensity = S[..., 1].clamp(0, 1)
        peak_features = torch.cat([
            self.mass_emb(mz),
            intensity.unsqueeze(-1), torch.sqrt(intensity + 1e-8).unsqueeze(-1),
            torch.log1p(10 * intensity).unsqueeze(-1),
        ], dim=-1)
        peak_base = self.peak_proj(peak_features)
        peak_base = torch.where(masked.unsqueeze(-1),
                                self.mask_token.expand(batch, count, -1), peak_base)
        peak_base = peak_base * peak_mask.unsqueeze(-1)
        tokens = torch.cat([
            self.cls.expand(batch, -1, -1),
            self.formula_proj(formula).unsqueeze(1),
            peak_base,
        ], dim=1)
        valid = torch.cat([
            torch.ones(batch, 2, dtype=torch.bool, device=S.device), peak_mask,
        ], dim=1)

        # 峰间 m/z 差仅作为观测关系；未知产物离子电荷时不称其为中性丢失。
        differences = (mz[:, :, None] - mz[:, None, :]).abs()
        peak_bias = self.relative_proj(self.diff_emb(differences)).permute(0, 3, 1, 2)
        edge_valid = peak_mask & ~masked
        peak_bias = peak_bias * (edge_valid[:, None, :, None] & edge_valid[:, None, None, :])
        relation_bias = peak_bias.new_zeros(batch, peak_bias.shape[1], count + 2, count + 2)
        relation_bias[:, :, 2:, 2:] = peak_bias
        # Mask invalid keys, not entire padded query rows. The global and
        # formula tokens are always valid, so every softmax row stays defined.
        attn_mask = ~valid[:, None, None, :].expand(
            -1, peak_bias.shape[1], count + 2, -1
        )
        x = tokens
        for layer in self.layers:
            x = layer(x, attn_mask, valid, relation_bias)
        x = self.norm(x)
        g_s = x[:, 0]
        h_k = x[:, 2:] * peak_mask.unsqueeze(-1)
        if not return_aux:
            return h_k, g_s
        context = self.context_norm(h_k - peak_base)
        auxiliary = {
            "z_global": F.normalize(self.global_head(g_s), dim=-1),
            "z_peak": F.normalize(self.peak_head(context), dim=-1) * peak_mask.unsqueeze(-1),
        }
        if return_metadata_aux:
            auxiliary["metadata"] = {
                "instrument_logits": self.aux_instrument_head(g_s),
                "ion_mode_logits": self.aux_ion_mode_head(g_s),
                "adduct_logits": self.aux_adduct_head(g_s),
                "energy": self.aux_energy_head(g_s),
                "precursor": self.aux_precursor_head(g_s),
            }
        if return_mask:
            auxiliary["mask_mass_logits"] = self.mask_mass_head(h_k)
            auxiliary["mask_intensity"] = self.mask_intensity_head(h_k).squeeze(-1)
        return h_k, g_s, auxiliary
