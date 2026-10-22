"""常规/基准谱图编码器 (Baseline Spectra Encoder)。

作为消融实验的对照基线：
- 输入：(m/z, intensity) 原始二维特征；
- 结构：简易 2 层 MLP 逐峰投影，配合丰度加权池化 (Intensity-weighted Average Pooling)；
- 特意不包含：高频傅里叶正弦编码 (Sinusoidal Mass Embedding)、前体中性丢失编码 (Neutral Loss)、
  可学习 CLS 条件融合与深层 Transformer 自注意力交互。
- 接口：与 SpectraEncoder 保持严格一致，返回 (h_k, g_S)。
"""
from __future__ import annotations

from typing import Any, Mapping
import torch
import torch.nn as nn
import torch.nn.functional as F


class BaselineSpectraEncoder(nn.Module):
    """常规谱图编码器基线 (Baseline MLP + Weighted Pooling)。"""

    def __init__(
        self,
        hidden_dim: int = 256,
        max_peaks: int = 60,
        dropout: float = 0.1,
        **kwargs: Any,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.max_peaks = max_peaks

        # 简单两层 MLP 将 (m/z, intensity) 投影至 hidden_dim
        self.peak_mlp = nn.Sequential(
            nn.Linear(2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )

        # 全局池化后轻量变换
        self.global_proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )

    def forward(
        self,
        S: torch.Tensor,
        peak_mask: torch.Tensor,
        conditions: Mapping[str, torch.Tensor] | None = None,
        precursor_mz: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        :param S: (bs, K, 2)，[m/z, intensity]
        :param peak_mask: (bs, K) 布尔掩码
        :param conditions: 忽略 (基线不具备实验物理感知条件融合)
        :param precursor_mz: 忽略
        :return: (h_k, g_S)
            - h_k: (bs, K, hidden_dim) 逐峰表征
            - g_S: (bs, hidden_dim) 全局谱表征
        """
        bs, K, _ = S.shape

        # 1. 逐峰投影
        h_k = self.peak_mlp(S)  # (bs, K, d)
        h_k = h_k * peak_mask.unsqueeze(-1).float()

        # 2. 传统强度加权平均池化 (Intensity-weighted pooling)
        intensities = S[..., 1].clamp(min=0.0) * peak_mask.float()  # (bs, K)
        weights = intensities / (intensities.sum(dim=-1, keepdim=True) + 1e-8)  # (bs, K)
        g_pool = (h_k * weights.unsqueeze(-1)).sum(dim=1)  # (bs, d)

        # 3. 全局映射
        g_S = self.global_proj(g_pool)

        return h_k, g_S
