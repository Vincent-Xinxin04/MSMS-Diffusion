"""FEG-Diff 具体数据集：从预处理文件加载分子-质谱样本。"""
from __future__ import annotations

import pickle
from typing import Any

import numpy as np

from src.datasets.abstract_dataset import AbstractDataset


class FEGDiffDataset(AbstractDataset):
    """加载由 data_processing/build_dataset.py 生成的预处理样本。

    每个样本为 dict，至少包含：
    - X: (n, dx) 原子类型 One-hot
    - A: (n, n, de) 干净键邻接 One-hot
    - S: (K, 2) 质谱峰 (归一化 m/z, 归一化强度)
    - M_valid: (K,) 谱峰有效性掩码
    - M_co: (K, n, n) 真实成对共属张量 M*
    - B_cleave: (K, n, n) 真实边界断裂张量 B*
    - A_frag: (K, n, n, de) 碎片内部键型张量 A^(F_k)
    """

    @classmethod
    def from_pickle(cls, path: str) -> "FEGDiffDataset":
        with open(path, "rb") as f:
            samples = pickle.load(f)
        return cls(samples)

    @classmethod
    def from_json(cls, path: str) -> "FEGDiffDataset":
        import json

        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        samples = []
        for item in raw:
            samples.append(
                {
                    "X": np.asarray(item["X"], dtype=np.float32),
                    "A": np.asarray(item["A"], dtype=np.float32),
                    "S": np.asarray(item["S"], dtype=np.float32),
                    "M_valid": np.asarray(item["M_valid"], dtype=np.float32),
                    "M_co": np.asarray(item["M_co"], dtype=np.float32),
                    "B_cleave": np.asarray(item["B_cleave"], dtype=np.float32),
                    "A_frag": np.asarray(item["A_frag"], dtype=np.float32),
                }
            )
        return cls(samples)
