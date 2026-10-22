"""常规/基准分子编码器 (Baseline Molecule Encoder)。

作为消融实验的对照基线：
- 输入：标准 2048 维 Morgan (ECFP4) 二元指纹 (不融合 166 维 MACCS 官能团特征)；
- 结构：简易 2 层前馈网络 (Linear + ReLU + Linear)，无深层残差、BatchNorm 与多层投影；
- 接口：与 MoleculeEncoder 保持一致，接收分子指纹并输出归一化向量 (bs, hidden_dim)。
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class BaselineMoleculeEncoder(nn.Module):
    """常规分子结构编码器基线 (Simple MLP on Morgan ECFP4)。"""

    def __init__(
        self,
        hidden_dim: int = 256,
        in_dim: int = 2048,
        dropout: float = 0.1,
        **kwargs,
    ):
        super().__init__()
        self.in_dim = in_dim
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, fp: torch.Tensor) -> torch.Tensor:
        """
        :param fp: (bs, total_fp_dim) 的分子指纹向量。若输入维度 > in_dim，自动截取前 in_dim 维 (即纯 ECFP4)。
        :return: (bs, hidden_dim) L2 归一化分子表征向量
        """
        if fp.shape[-1] > self.in_dim:
            fp_in = fp[..., :self.in_dim]
        else:
            fp_in = fp
        h = self.net(fp_in)
        return F.normalize(h, p=2, dim=-1)
