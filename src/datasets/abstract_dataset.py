"""数据集基类：分子-质谱样本的加载与批次化（含变长图/谱的填充）。"""
from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset


class AbstractDataset(Dataset):
    """抽象数据集，提供统一的变长填充 collate。"""

    def __init__(self, samples: list[dict[str, Any]]):
        self.samples = samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self.samples[idx]

    @staticmethod
    def collate_fn(batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        """将一批样本填充为规整张量。

        填充规则：
        - 图节点填充到批次内最大 n，谱峰填充到最大 K；
        - 用 node_mask / peak_mask 标记真实位置。
        """
        bs = len(batch)
        max_n = max(s["X"].shape[0] for s in batch)
        max_K = max(s["S"].shape[0] for s in batch)
        dx = batch[0]["X"].shape[1]
        de = batch[0]["A"].shape[2]

        X = torch.zeros(bs, max_n, dx)
        A = torch.zeros(bs, max_n, max_n, de)
        S = torch.zeros(bs, max_K, 2)
        node_mask = torch.zeros(bs, max_n, dtype=torch.bool)
        peak_mask = torch.zeros(bs, max_K, dtype=torch.bool)

        M_valid = torch.zeros(bs, max_K)
        M_co = torch.zeros(bs, max_K, max_n, max_n)
        B_cleave = torch.zeros(bs, max_K, max_n, max_n)
        A_frag = torch.zeros(bs, max_K, max_n, max_n, de)

        for b, s in enumerate(batch):
            n = s["X"].shape[0]
            K = s["S"].shape[0]

            X[b, :n] = torch.as_tensor(s["X"], dtype=torch.float32)
            A[b, :n, :n] = torch.as_tensor(s["A"], dtype=torch.float32)
            S[b, :K] = torch.as_tensor(s["S"], dtype=torch.float32)
            node_mask[b, :n] = True
            peak_mask[b, :K] = True

            M_valid[b, :K] = torch.as_tensor(s["M_valid"], dtype=torch.float32)
            M_co[b, :K, :n, :n] = torch.as_tensor(s["M_co"], dtype=torch.float32)
            B_cleave[b, :K, :n, :n] = torch.as_tensor(s["B_cleave"], dtype=torch.float32)
            A_frag[b, :K, :n, :n] = torch.as_tensor(s["A_frag"], dtype=torch.float32)

        return {
            "X": X,
            "A": A,
            "S": S,
            "node_mask": node_mask,
            "peak_mask": peak_mask,
            "M_valid": M_valid,
            "M_co": M_co,
            "B_cleave": B_cleave,
            "A_frag": A_frag,
        }


def compute_edge_marginals(
    A_list: list[np.ndarray],
    num_bond_types: int = 5,
) -> torch.Tensor:
    """由干净邻接张量集合计算键类别经验边缘分布 m ∈ Δ^{d_e-1}。"""
    counts = np.zeros(num_bond_types, dtype=np.float64)
    total = 0.0
    for A in A_list:
        n = A.shape[0]
        for i in range(n):
            for j in range(i + 1, n):
                counts += A[i, j]
                total += 1.0
    if total == 0:
        # 退化为均匀分布
        return torch.ones(num_bond_types) / num_bond_types
    m = counts / total
    m = np.maximum(m, 1e-6)
    m = m / m.sum()
    return torch.tensor(m, dtype=torch.float32)
