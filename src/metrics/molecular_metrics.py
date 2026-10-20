"""分子级评估指标：合法性、唯一性与新颖性。"""
from __future__ import annotations

from typing import Optional

from rdkit import Chem

from src.metrics.abstract_metrics import AbstractMetric


def compute_validity(smiles_list: list[Optional[str]]) -> float:
    """返回化学合法 SMILES 的比例。"""
    valid = 0
    for s in smiles_list:
        if s and Chem.MolFromSmiles(s) is not None:
            valid += 1
    return valid / len(smiles_list) if smiles_list else 0.0


def compute_uniqueness(smiles_list: list[Optional[str]]) -> float:
    """返回唯一（去重后）合法 SMILES 的比例。"""
    valid = [s for s in smiles_list if s and Chem.MolFromSmiles(s) is not None]
    if not valid:
        return 0.0
    return len(set(valid)) / len(valid)


def compute_novelty(
    smiles_list: list[Optional[str]], train_smiles: set[str]
) -> float:
    """返回不在训练集中的合法 SMILES 比例。"""
    valid = [s for s in smiles_list if s and Chem.MolFromSmiles(s) is not None]
    if not valid:
        return 0.0
    novel = sum(1 for s in valid if s not in train_smiles)
    return novel / len(valid)


def compute_exact_match(
    smiles_list: list[Optional[str]], ref_smiles: list[Optional[str]]
) -> float:
    """返回与参考分子完全一致的比例（可按规范 SMILES 归一）。"""
    if not smiles_list:
        return 0.0
    hits = 0
    for s, ref in zip(smiles_list, ref_smiles):
        if s is None or ref is None:
            continue
        m1, m2 = Chem.MolFromSmiles(s), Chem.MolFromSmiles(ref)
        if m1 is not None and m2 is not None:
            if Chem.MolToSmiles(m1, canonical=True) == Chem.MolToSmiles(m2, canonical=True):
                hits += 1
    return hits / len(smiles_list)


class MolecularMetrics(AbstractMetric):
    """汇总合法性/唯一性/新颖性指标。"""

    def __init__(self, train_smiles: Optional[set[str]] = None):
        super().__init__("molecular")
        self.train_smiles = train_smiles or set()

    def __call__(self, smiles_list: list[Optional[str]]) -> dict[str, float]:
        return {
            "validity": compute_validity(smiles_list),
            "uniqueness": compute_uniqueness(smiles_list),
            "novelty": compute_novelty(smiles_list, self.train_smiles),
        }
