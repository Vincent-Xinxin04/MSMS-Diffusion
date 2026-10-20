"""质谱编码器：将实验 MS/MS 谱峰编码为逐峰表征与全局表征。

输入 S = {(m_k, I_k)}，编码器输出：
- h_k^S: 逐峰条件特征 (bs, K, d)
- g_S:   强度加权的全局谱表征 (bs, d)，用于注入图骨干。
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.layers import MLP


class SpectraEncoder(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        num_layers: int = 3,
        num_heads: int = 4,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads

        # 输入：归一化 m/z 与强度 (2 维)
        self.mlp_in = MLP([2, hidden_dim, hidden_dim])
        self.layers = nn.ModuleList(
            [SpectraTransformerLayer(hidden_dim, num_heads, dropout) for _ in range(num_layers)]
        )
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        S: torch.Tensor,
        peak_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """编码质谱。

        :param S: (bs, K, 2)，第 0 维为归一化 m/z，第 1 维为归一化强度。
        :param peak_mask: (bs, K) 的 bool 掩码，True 表示真实峰。
        :return: (h_k, g_S)，分别为 (bs, K, d) 与 (bs, d)。
        """
        h = self.mlp_in(S)  # (bs, K, d)

        # 自注意力掩码
        attn_mask = peak_mask.unsqueeze(1).unsqueeze(2) * peak_mask.unsqueeze(1).unsqueeze(3)
        attn_mask = attn_mask.expand(-1, self.num_heads, -1, -1)
        attn_mask = ~attn_mask.bool()

        for layer in self.layers:
            h = layer(h, attn_mask, peak_mask)
        h = self.norm(h)

        # 强度加权池化得到全局谱表征
        intensity = S[..., 1:2]  # (bs, K, 1)
        weighted = h * intensity
        denom = intensity.sum(dim=1, keepdim=True).clamp(min=1e-6)
        g = weighted.sum(dim=1, keepdim=False) / denom  # (bs, d)

        h = h * peak_mask.unsqueeze(-1).float()
        return h, g


class SpectraTransformerLayer(nn.Module):
    """谱峰间的自注意力层。"""

    def __init__(self, hidden_dim: int, num_heads: int, dropout: float = 0.0):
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
        peak_mask: torch.Tensor,
    ) -> torch.Tensor:
        bs, K, d = x.shape
        qkv = self.qkv(x).reshape(bs, K, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)  # (bs, h, K, d_h)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        attn = (q @ k.transpose(-1, -2)) / math.sqrt(self.head_dim)
        attn = attn.masked_fill(attn_mask, float("-inf"))
        attn = F.softmax(attn, dim=-1)
        attn = attn.masked_fill(torch.isnan(attn), 0.0)
        out = attn @ v  # (bs, h, K, d_h)
        out = out.transpose(1, 2).reshape(bs, K, d)
        out = self.out(out)
        x = self.norm1(x + F.dropout(out, p=self.dropout, training=self.training))
        x = x * peak_mask.unsqueeze(-1).float()
        x = self.norm2(x + F.dropout(self.mlp(x), p=self.dropout, training=self.training))
        return x * peak_mask.unsqueeze(-1).float()
