"""Morgan 指纹编码器 (Morgan Fingerprint Encoder)。

作为消融实验的基础分子表征方案：
- 输入：标准 2048 维 Morgan (ECFP4) 二元化学指纹；
- 结构：简易 2 层前馈神经网络 (Linear + ReLU + Dropout + Linear)；
- 特意不包含：SMILES 字符序列切分、原子级掩码拓扑建模 (MMM) 与深层自注意力机制。
- 接口：接收分子指纹并输出 L2 归一化分子表征向量 (bs, hidden_dim)。
"""
from __future__ import annotations

from typing import Any
import torch
import torch.nn as nn
import torch.nn.functional as F


class MorganFingerprintEncoder(nn.Module):
    """Morgan 指纹编码器 (Morgan Fingerprint Encoder)。"""

    def __init__(
        self,
        hidden_dim: int = 256,
        in_dim: int = 2048,
        dropout: float = 0.1,
        **kwargs: Any,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.in_dim = in_dim
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(
        self,
        fp: torch.Tensor,
        mask_prob: float = 0.0,
        device: torch.device | None = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        """
        :param fp: (bs, total_fp_dim) 的分子指纹向量。若输入维度 > in_dim，自动截取前 in_dim 维 (即纯 ECFP4)。
        :return: (bs, hidden_dim) L2 归一化分子表征向量
        """
        if not isinstance(fp, torch.Tensor):
            raise TypeError(f"MorganFingerprintEncoder 仅接收指纹张量输入，实际传入类型: {type(fp)}")
        if device is not None:
            fp = fp.to(device)

        if fp.shape[-1] > self.in_dim:
            fp_in = fp[..., :self.in_dim]
        else:
            fp_in = fp
        h = self.net(fp_in)
        return F.normalize(h, p=2, dim=-1)


# 保持兼容别名
BaselineMoleculeEncoder = MorganFingerprintEncoder
