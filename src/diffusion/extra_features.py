"""从当前（可能已加噪）分子图提取轻量结构特征。

FEG-Diff 骨干输入为 (X, A^t, S, PE(t))，本模块提供的结构特征为可选的
附加输入（如节点度、共享邻居数），用于增强置换等变表征；默认关闭。
"""
from __future__ import annotations

import torch


def edge_presence(E: torch.Tensor) -> torch.Tensor:
    """将 One-hot 边张量转为二值“是否存在共价键”指示（类别 0 为无键）。

    :param E: (bs, n, n, d_e)
    :return: (bs, n, n) 的浮点指示，E[..., 0] 为无键，故取 1 - E[..., 0]
    """
    return 1.0 - E[..., 0]


def compute_extra_node_features(E: torch.Tensor, node_mask: torch.Tensor) -> torch.Tensor:
    """计算节点度特征（当前图连通度）。

    :return: (bs, n, 1) 的度特征
    """
    presence = edge_presence(E)  # (bs, n, n)
    degree = presence.sum(dim=-1, keepdim=True)  # (bs, n, 1)
    return degree * node_mask.unsqueeze(-1).float()


def compute_extra_edge_features(
    E: torch.Tensor, node_mask: torch.Tensor
) -> torch.Tensor:
    """计算共享邻居数（作为边特征），衡量两原子的一阶共邻结构。

    :return: (bs, n, n, 1) 的共享邻居特征
    """
    presence = edge_presence(E)  # (bs, n, n)
    presence = presence * node_mask.unsqueeze(1) * node_mask.unsqueeze(2)
    shared = torch.einsum("bij,bjk->bik", presence, presence)  # (bs, n, n)
    return shared.unsqueeze(-1)
