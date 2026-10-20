"""基础网络层：时间编码、FiLM 条件、多层感知机。"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def sinusoidal_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    """正弦时间/位置编码 PE(t)。

    :param t: (bs,) 的归一化时间或任意标量
    :param dim: 输出维度
    :return: (bs, dim) 的编码向量
    """
    t = t.float()
    half = dim // 2
    freqs = torch.exp(
        -math.log(10000.0) * torch.arange(half, device=t.device) / half
    )
    args = t.unsqueeze(-1) * freqs.unsqueeze(0)  # (bs, half)
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
    if dim % 2 == 1:
        emb = F.pad(emb, (0, 1))
    return emb


class MLP(nn.Module):
    """简单多层感知机。"""

    def __init__(self, dims: list[int], activation: nn.Module = nn.SiLU(), dropout: float = 0.0):
        super().__init__()
        layers = []
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            if i < len(dims) - 2:
                layers.append(activation)
                if dropout > 0:
                    layers.append(nn.Dropout(dropout))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class FiLM(nn.Module):
    """特征级线性调制：用条件向量生成 scale/shift 并作用于输入。"""

    def __init__(self, hidden_dim: int, cond_dim: int):
        super().__init__()
        self.scale = nn.Linear(cond_dim, hidden_dim)
        self.shift = nn.Linear(cond_dim, hidden_dim)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        # x: (..., hidden_dim), cond: (..., cond_dim)
        gamma = self.scale(cond) + 1.0
        beta = self.shift(cond)
        return x * gamma + beta


class PreNorm(nn.Module):
    """带残差的前置 LayerNorm 包装。"""

    def __init__(self, dim: int, fn: nn.Module):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fn = fn

    def forward(self, x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        return self.fn(self.norm(x), *args, **kwargs) + x
