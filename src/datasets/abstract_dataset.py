"""变长母体图、谱图与实验条件批次化。

node_mask / peak_mask 区分真实输入与填充，M_valid 仅代表监督可用性。
稀疏候选保留在 CPU 元数据中，条件张量由训练器递归移至目标设备。
"""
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
    def collate_fn(batch: list[dict[str, Any]]) -> dict[str, Any]:
        """将一批样本填充为规整张量。

        填充规则：
        - 图节点填充到批次内最大 n，谱峰填充到最大 K；
        - 用 node_mask / peak_mask 标记真实位置。
        """
        bs = len(batch)
        max_n = max(s["X"].shape[0] for s in batch)
        max_K = max(1, max(s["S"].shape[0] for s in batch))
        dx = batch[0]["X"].shape[1]
        de = batch[0]["A"].shape[2]

        X = torch.zeros(bs, max_n, dx)
        A = torch.zeros(bs, max_n, max_n, de)
        S = torch.zeros(bs, max_K, 2)
        node_mask = torch.zeros(bs, max_n, dtype=torch.bool)
        peak_mask = torch.zeros(bs, max_K, dtype=torch.bool)

        M_valid = torch.zeros(bs, max_K)
        has_dense_targets = all(
            all(key in sample for key in ("M_co", "B_cleave", "A_frag"))
            for sample in batch
        )
        if has_dense_targets:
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

            M_valid[b, :K] = torch.as_tensor(
                s.get("M_valid", np.zeros(K, dtype=np.float32)), dtype=torch.float32
            )
            if has_dense_targets:
                M_co[b, :K, :n, :n] = torch.as_tensor(s["M_co"], dtype=torch.float32)
                B_cleave[b, :K, :n, :n] = torch.as_tensor(s["B_cleave"], dtype=torch.float32)
                A_frag[b, :K, :n, :n] = torch.as_tensor(s["A_frag"], dtype=torch.float32)

        result = {
            "X": X,
            "A": A,
            "S": S,
            "node_mask": node_mask,
            "peak_mask": peak_mask,
            "M_valid": M_valid,
        }
        if has_dense_targets:
            result.update(M_co=M_co, B_cleave=B_cleave, A_frag=A_frag)
        if all("candidate_mappings" in sample for sample in batch):
            # Candidate masks stay sparse on CPU and are expanded only while
            # calculating the supervision loss for annotated peaks.
            result["candidate_mappings"] = [sample["candidate_mappings"] for sample in batch]
        if all("fragment_candidates" in sample for sample in batch):
            result["fragment_candidates"] = [sample["fragment_candidates"] for sample in batch]
        from src.datasets.condition_vocab import SpectrumCondition, collate_conditions
        result["conditions"] = collate_conditions([sample.get("conditions") or SpectrumCondition.from_record({"formula": sample.get("formula")}) for sample in batch])
        return result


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
