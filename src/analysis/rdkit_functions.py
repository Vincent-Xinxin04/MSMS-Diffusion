"""RDKit 化学工具：分子图 <-> RDKit Mol 转换与价态校验。"""
from __future__ import annotations

import re
from typing import Optional

import numpy as np
import torch
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Chem import rdMolDescriptors

# 与配置中 atom_types 顺序一致
DEFAULT_ATOM_TYPES = [
    "C", "N", "O", "S", "P", "F", "Cl", "Br", "I", "B", "Si", "Se",
    "As", "Ag", "Au", "Co", "Cu", "Fe", "Pt", "Sn", "V", "D",
]

# 键类别 -> RDKit 键型
BOND_TYPE_TO_RDKIT = {
    0: None,
    1: Chem.BondType.SINGLE,
    2: Chem.BondType.DOUBLE,
    3: Chem.BondType.TRIPLE,
    4: Chem.BondType.AROMATIC,
}
RDKIT_TO_BOND_TYPE = {v: k for k, v in BOND_TYPE_TO_RDKIT.items() if v is not None}
RDKIT_TO_BOND_TYPE[Chem.BondType.SINGLE] = 1
RDKIT_TO_BOND_TYPE[Chem.BondType.DOUBLE] = 2
RDKIT_TO_BOND_TYPE[Chem.BondType.TRIPLE] = 3
RDKIT_TO_BOND_TYPE[Chem.BondType.AROMATIC] = 4


def atom_to_idx(symbol: str, atom_types: list[str] = DEFAULT_ATOM_TYPES) -> Optional[int]:
    """返回元素符号对应的 One-hot 索引，不在词表中返回 None。"""
    return atom_types.index(symbol) if symbol in atom_types else None


def atom_element_type(atom: Chem.Atom) -> str:
    """Preserve explicit deuterium as a distinct graph atom class."""
    if atom.GetSymbol() == "H" and atom.GetIsotope() == 2:
        return "D"
    return atom.GetSymbol()


def smiles_to_mol(smiles: str) -> Optional[Chem.Mol]:
    """解析 SMILES 为 RDKit Mol（失败返回 None）。"""
    if not smiles:
        return None
    try:
        mol = Chem.MolFromSmiles(smiles)
        return mol
    except Exception:
        return None


def mol_to_smiles(mol: Chem.Mol) -> str:
    """输出规范 SMILES。"""
    return Chem.MolToSmiles(mol, canonical=True)


def mol_to_graph(
    mol: Chem.Mol,
    atom_types: list[str] = DEFAULT_ATOM_TYPES,
    num_bond_types: int = 5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """将 RDKit Mol 转为 (X, A)。

    :return: X (n, dx) One-hot 原子类型；A (n, n, de) One-hot 键类型，无向对称。
    """
    n = mol.GetNumAtoms()
    dx = len(atom_types)
    de = num_bond_types

    X = torch.zeros(n, dx)
    A = torch.zeros(n, n, de)
    # 对角线初始化为“无键”
    A[:, :, 0] = 1.0

    for atom in mol.GetAtoms():
        idx = atom_to_idx(atom_element_type(atom), atom_types)
        if idx is not None:
            X[atom.GetIdx(), idx] = 1.0

    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        btype = RDKIT_TO_BOND_TYPE.get(bond.GetBondType(), 1)
        A[i, j, 0] = 0.0
        A[j, i, 0] = 0.0
        A[i, j, btype] = 1.0
        A[j, i, btype] = 1.0

    return X, A


def graph_to_mol(
    X: torch.Tensor,
    A: torch.Tensor,
    atom_types: list[str] = DEFAULT_ATOM_TYPES,
) -> Optional[Chem.Mol]:
    """由离散图 (X, A) 重建 RDKit Mol（失败返回 None）。

    :param X: (n, dx) 原子类型 One-hot（或类别索引）
    :param A: (n, n, de) 键类型 One-hot（或类别索引）
    """
    if isinstance(X, torch.Tensor):
        if X.dim() == 2:
            atom_idx = X.argmax(dim=-1).tolist()
        else:
            atom_idx = X.tolist()
    else:
        atom_idx = list(X)

    if isinstance(A, torch.Tensor):
        if A.dim() == 3:
            bond_idx = A.argmax(dim=-1).tolist()
        else:
            bond_idx = A.tolist()
    else:
        bond_idx = A

    n = len(atom_idx)
    mol = Chem.RWMol()
    for i in range(n):
        symbol = atom_types[int(atom_idx[i])]
        if symbol == "D":
            atom = Chem.Atom("H")
            atom.SetIsotope(2)
            mol.AddAtom(atom)
        else:
            mol.AddAtom(Chem.Atom(symbol))

    for i in range(n):
        for j in range(i + 1, n):
            btype = int(bond_idx[i][j])
            if btype == 0:
                continue
            mol.AddBond(i, j, BOND_TYPE_TO_RDKIT.get(btype, Chem.BondType.SINGLE))

    try:
        mol = mol.GetMol()
        Chem.SanitizeMol(mol)
        return mol
    except Exception:
        return None


def check_valency(mol: Chem.Mol) -> bool:
    """校验分子价态合法性（无过度成键）。"""
    if mol is None:
        return False
    try:
        Chem.SanitizeMol(mol)
    except Exception:
        return False

    # 常见元素最大价态
    max_valence = {
        "C": 4, "N": 4, "O": 2, "S": 6, "P": 5, "F": 1, "Cl": 1, "Br": 1,
        "I": 1, "B": 3, "Si": 4, "Se": 6, "As": 5, "H": 1,
    }
    for atom in mol.GetAtoms():
        symbol = atom.GetSymbol()
        explicit_valence = sum(bond.GetBondTypeAsDouble() for bond in atom.GetBonds())
        if symbol in max_valence and explicit_valence > max_valence[symbol]:
            return False
    return True


def graph_to_smiles(
    X: torch.Tensor,
    A: torch.Tensor,
    atom_types: list[str] = DEFAULT_ATOM_TYPES,
) -> Optional[str]:
    """由离散图输出规范 SMILES，非法则返回 None。"""
    mol = graph_to_mol(X, A, atom_types)
    if mol is None:
        return None
    try:
        return Chem.MolToSmiles(mol, canonical=True)
    except Exception:
        return None


def formula_to_X(
    formula: str,
    atom_types: list[str] = DEFAULT_ATOM_TYPES,
) -> Optional[torch.Tensor]:
    """由分子式构造重原子 One-hot 特征矩阵 X (n, dx)。

    忽略氢原子（氢不属于重原子表征空间），重原子按 atom_types 顺序排列。
    """
    if not formula:
        return None
    tokens = re.findall(r"([A-Z][a-z]?)(\d*)", formula)
    if not tokens or "".join(sym + num for sym, num in tokens) != formula:
        return None
    counts = {}
    for sym, num in tokens:
        counts[sym] = counts.get(sym, 0) + (int(num) if num else 1)
    if set(counts) - set(atom_types) - {"H"}:
        return None

    rows = []
    for sym in atom_types:
        cnt = counts.get(sym, 0)
        for _ in range(cnt):
            onehot = torch.zeros(len(atom_types))
            onehot[atom_types.index(sym)] = 1.0
            rows.append(onehot)

    if not rows:
        return None
    return torch.stack(rows, dim=0)


def parse_formula_counts(formula: str) -> dict[str, int] | None:
    """Parse a simple neutral molecular formula into element counts."""
    if not isinstance(formula, str) or not formula:
        return None
    tokens = re.findall(r"([A-Z][a-z]?)(\d*)", formula)
    if not tokens or "".join(sym + num for sym, num in tokens) != formula:
        return None
    counts: dict[str, int] = {}
    for symbol, number in tokens:
        counts[symbol] = counts.get(symbol, 0) + (int(number) if number else 1)
    return counts


def molecule_formula(mol: Chem.Mol) -> str:
    """返回含隐式氢的分子式；氘单列，其他同位素按元素合并。"""
    if not any(atom.GetIsotope() for atom in mol.GetAtoms()):
        return rdMolDescriptors.CalcMolFormula(mol)
    normalized = Chem.Mol(mol)
    for atom in normalized.GetAtoms():
        if atom.GetIsotope() and not (atom.GetSymbol() == "H" and atom.GetIsotope() == 2):
            atom.SetIsotope(0)
    return rdMolDescriptors.CalcMolFormula(normalized, separateIsotopes=True)


def matches_formula(mol: Chem.Mol | None, formula: str) -> bool:
    """Check all element counts, including the implicit hydrogens in a graph."""
    if mol is None:
        return False
    target = parse_formula_counts(formula)
    generated = parse_formula_counts(molecule_formula(mol))
    return target is not None and target == generated


def mol_to_formula(mol: Chem.Mol) -> str:
    """返回分子式字符串。"""
    from collections import Counter

    cnt = Counter(atom_element_type(atom) for atom in mol.GetAtoms())
    order = ["C", "H", "N", "O", "S", "P", "F", "Cl", "Br"]
    parts = []
    for sym in order:
        if sym in cnt:
            parts.append(f"{sym}{cnt[sym] if cnt[sym] > 1 else ''}")
    for sym in sorted(cnt.keys()):
        if sym not in order:
            parts.append(f"{sym}{cnt[sym] if cnt[sym] > 1 else ''}")
    return "".join(parts)
