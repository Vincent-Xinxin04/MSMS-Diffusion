"""RDKit 化学工具：分子图 <-> RDKit Mol 转换与价态校验。"""
from __future__ import annotations

import re
from itertools import combinations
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
    kekulize_aromatic_bonds: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """将 RDKit Mol 转为 (X, A)。

    :return: X (n, dx) One-hot 原子类型；A (n, n, de) One-hot 键类型，无向对称。
    """
    if kekulize_aromatic_bonds:
        # Work on a copy: Kekulize mutates aromatic flags and bond types.
        mol = Chem.Mol(mol)
        try:
            Chem.Kekulize(mol, clearAromaticFlags=True)
        except Exception as exc:
            raise ValueError(f"无法将分子转换为 Kekulé 键表示: {exc}") from exc

    n = mol.GetNumAtoms()
    dx = len(atom_types)
    de = num_bond_types

    X = torch.zeros(n, dx)
    A = torch.zeros(n, n, de)
    if de < 2:
        raise ValueError("num_bond_types 必须至少包含无键和一种共价键")
    # 对角线初始化为“无键”
    A[:, :, 0] = 1.0

    for atom in mol.GetAtoms():
        idx = atom_to_idx(atom_element_type(atom), atom_types)
        if idx is None:
            raise ValueError(
                f"分子包含词表外元素: {atom_element_type(atom)!r}"
            )
        X[atom.GetIdx(), idx] = 1.0

    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        btype = RDKIT_TO_BOND_TYPE.get(bond.GetBondType())
        if btype is None:
            raise ValueError(f"不支持的 RDKit 键类型: {bond.GetBondType()}")
        if btype >= de:
            raise ValueError(f"键类别 {btype} 超出 num_bond_types={de}")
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
    """由离散图重建 RDKit Mol；需要失败原因时调用 diagnostic 版本。"""
    molecule, _ = graph_to_mol_with_diagnostics(X, A, atom_types)
    return molecule


def graph_to_mol_with_diagnostics(
    X: torch.Tensor,
    A: torch.Tensor,
    atom_types: list[str] = DEFAULT_ATOM_TYPES,
    target_formula: str | None = None,
) -> tuple[Optional[Chem.Mol], dict]:
    """重建 RDKit Mol，同时保留解码、键构造和 sanitization 诊断。

    诊断包含失败阶段、RDKit 错误、上三角键类别计数、原子键级和，以及
    实际采样的稀疏边列表，便于在推理结果中定位不合法图。
    """
    diagnostic = {
        "stage": "input",
        "error_type": None,
        "error": None,
        "n_atoms": 0,
        "bond_type_counts": {},
        "asymmetric_pair_count": 0,
        "self_loop_count": 0,
        "atom_valences": [],
        "sampled_edges": [],
    }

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
    diagnostic["n_atoms"] = n
    if len(bond_idx) != n or any(len(row) != n for row in bond_idx):
        diagnostic.update({
            "stage": "input_shape",
            "error_type": "ValueError",
            "error": f"bond matrix must be {n}x{n}",
        })
        return None, diagnostic

    bond_names = {0: "none", 1: "single", 2: "double", 3: "triple", 4: "aromatic"}
    bond_orders = {0: 0.0, 1: 1.0, 2: 2.0, 3: 3.0, 4: 1.5}
    bond_counts = {name: 0 for name in bond_names.values()}
    valence_sums = [0.0] * n
    valence_neighbors = [0] * n
    aromatic_atoms = [False] * n
    for i in range(n):
        for j in range(i + 1, n):
            if int(bond_idx[i][j]) == 4:
                aromatic_atoms[i] = True
                aromatic_atoms[j] = True
    atom_symbols = []
    for i in range(n):
        try:
            atom_type_idx = int(atom_idx[i])
            if atom_type_idx < 0 or atom_type_idx >= len(atom_types):
                raise ValueError(f"atom class {atom_type_idx} is outside atom_types")
            symbol = atom_types[atom_type_idx]
            atom_symbols.append(symbol)
        except Exception as exc:
            diagnostic.update({
                "stage": "atom_construction",
                "error_type": type(exc).__name__,
                "error": str(exc)[:1000],
                "atom_index": i,
            })
            return None, diagnostic

    edge_rows = []
    asymmetric_pairs = 0
    self_loops = 0
    mol = Chem.RWMol()
    for atom_index, symbol in enumerate(atom_symbols):
        if symbol == "D":
            atom = Chem.Atom("H")
            atom.SetIsotope(2)
        else:
            atom = Chem.Atom(symbol)
        if aromatic_atoms[atom_index] and symbol != "D":
            atom.SetIsAromatic(True)
        mol.AddAtom(atom)
    for i in range(n):
        if int(bond_idx[i][i]) != 0:
            self_loops += 1
        for j in range(i + 1, n):
            btype = int(bond_idx[i][j])
            reverse_btype = int(bond_idx[j][i])
            asymmetric_pairs += int(btype != reverse_btype)
            bond_counts[bond_names.get(btype, "unknown")] = (
                bond_counts.get(bond_names.get(btype, "unknown"), 0) + 1
            )
            if btype == 0:
                continue
            if btype not in BOND_TYPE_TO_RDKIT:
                diagnostic.update({
                    "stage": "bond_construction",
                    "error_type": "ValueError",
                    "error": f"unknown bond class {btype} at edge ({i}, {j})",
                })
                return None, diagnostic
            bond_order = bond_orders[btype]
            valence_sums[i] += bond_order
            valence_sums[j] += bond_order
            valence_neighbors[i] += 1
            valence_neighbors[j] += 1
            edge_rows.append({"i": i, "j": j, "bond_type": bond_names[btype]})
            try:
                mol.AddBond(i, j, BOND_TYPE_TO_RDKIT[btype])
            except Exception as exc:
                diagnostic.update({
                    "stage": "bond_construction",
                    "error_type": type(exc).__name__,
                    "error": str(exc)[:1000],
                    "edge": {"i": i, "j": j, "bond_type": bond_names[btype]},
                })
                return None, diagnostic

    diagnostic.update({
        "stage": "sanitize",
        "bond_type_counts": bond_counts,
        "asymmetric_pair_count": asymmetric_pairs,
        "self_loop_count": self_loops,
        "atom_valences": [
            {
                "index": i,
                "element": atom_symbols[i],
                "bond_order_sum": valence_sums[i],
                "heavy_or_explicit_neighbors": valence_neighbors[i],
            }
            for i in range(n)
        ],
        "aromatic_atom_count": sum(aromatic_atoms),
        "sampled_edges": edge_rows,
    })

    unsanitized = mol.GetMol()
    aromatic_nitrogens = [i for i, symbol in enumerate(atom_symbols)
                          if symbol == "N" and aromatic_atoms[i]
                          and sum(int(bond_idx[i][j]) == 4 for j in range(n)) == 2
                          and valence_neighbors[i] == 2]
    first_valid = None
    first_error = None
    chosen_hydrogens: tuple[int, ...] = ()
    # The element/edge graph does not encode pyrrolic [nH]. Try only the
    # ambiguous two-neighbour aromatic nitrogens, using the known formula to
    # select an assignment. Keep the unmodified graph if no assignment works.
    candidate_indices = aromatic_nitrogens[:6]
    assignments = (indices for size in range(len(candidate_indices) + 1)
                   for indices in combinations(candidate_indices, size))
    for hydrogen_indices in assignments:
        candidate = Chem.Mol(unsanitized)
        for atom_index in hydrogen_indices:
            atom = candidate.GetAtomWithIdx(atom_index)
            atom.SetNumExplicitHs(1)
            atom.SetNoImplicit(True)
        try:
            Chem.SanitizeMol(candidate)
        except Exception as exc:
            if first_error is None:
                first_error = exc
            continue
        if first_valid is None:
            first_valid = candidate
            chosen_hydrogens = hydrogen_indices
        if target_formula is None or matches_formula(candidate, target_formula):
            first_valid = candidate
            chosen_hydrogens = hydrogen_indices
            break
    if first_valid is None:
        exc = first_error or ValueError("no valid aromatic nitrogen H assignment")
        diagnostic.update({
            "stage": "sanitize",
            "error_type": type(exc).__name__,
            "error": str(exc)[:1000],
        })
        return None, diagnostic
    mol = first_valid
    diagnostic["inferred_aromatic_nh_indices"] = list(chosen_hydrogens)
    try:
        diagnostic["canonical_smiles"] = Chem.MolToSmiles(mol, canonical=True)
        diagnostic["generated_formula"] = molecule_formula(mol)
        diagnostic["stage"] = "complete"
        diagnostic["error"] = None
        return mol, diagnostic
    except Exception as exc:
        diagnostic.update({
            "stage": "serialization",
            "error_type": type(exc).__name__,
            "error": str(exc)[:1000],
        })
        return None, diagnostic


def audit_smiles_graph_roundtrip(
    smiles: str,
    atom_types: list[str] = DEFAULT_ATOM_TYPES,
    num_bond_types: int = 5,
) -> dict:
    """检查真实 SMILES 经分子图往返后是否保持结构和分子式。"""
    result = {
        "ok": False,
        "input_smiles": smiles,
        "canonical_connectivity_smiles": None,
        "roundtrip_connectivity_smiles": None,
        "input_formula": None,
        "roundtrip_formula": None,
        "error": None,
        "decode": None,
    }
    molecule = smiles_to_mol(smiles)
    if molecule is None:
        result["error"] = "input SMILES could not be parsed"
        return result
    unsupported = sorted({
        atom_element_type(atom) for atom in molecule.GetAtoms()
        if atom_element_type(atom) not in atom_types
    })
    if unsupported:
        result["error"] = f"elements absent from atom vocabulary: {unsupported}"
        return result

    connectivity_only = Chem.Mol(molecule)
    Chem.RemoveStereochemistry(connectivity_only)
    result["canonical_connectivity_smiles"] = Chem.MolToSmiles(
        connectivity_only, canonical=True
    )
    result["input_formula"] = molecule_formula(molecule)
    X, A = mol_to_graph(molecule, atom_types, num_bond_types)
    rebuilt, decode = graph_to_mol_with_diagnostics(
        X, A, atom_types, target_formula=result["input_formula"]
    )
    result["decode"] = decode
    if rebuilt is None:
        result["error"] = decode.get("error") or "graph decoding failed"
        return result

    rebuilt_connectivity = Chem.Mol(rebuilt)
    Chem.RemoveStereochemistry(rebuilt_connectivity)
    result["roundtrip_connectivity_smiles"] = Chem.MolToSmiles(
        rebuilt_connectivity, canonical=True
    )
    result["roundtrip_formula"] = molecule_formula(rebuilt)
    result["ok"] = (
        result["canonical_connectivity_smiles"] == result["roundtrip_connectivity_smiles"]
        and result["input_formula"] == result["roundtrip_formula"]
    )
    if not result["ok"]:
        result["error"] = "SMILES/graph roundtrip changed canonical structure or formula"
    return result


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
    # RDKit may append net charge; formula conditioning uses elemental atom counts.
    formula = re.sub(r"[+-]\d*$", "", formula)
    tokens = re.findall(r"([A-Z][a-z]?)(\d*)", formula)
    if not tokens or "".join(sym + num for sym, num in tokens) != formula:
        return None
    counts: dict[str, int] = {}
    for symbol, number in tokens:
        counts[symbol] = counts.get(symbol, 0) + (int(number) if number else 1)
    return counts


def formula_counts_match(first: str, second: str) -> bool:
    """Compare elemental formulas while treating D as an isotope of H."""
    first_counts = parse_formula_counts(first)
    second_counts = parse_formula_counts(second)
    if first_counts is None or second_counts is None:
        return False

    def combine_hydrogen_isotopes(counts: dict[str, int]) -> dict[str, int]:
        combined = dict(counts)
        hydrogen_total = combined.pop("H", 0) + combined.pop("D", 0)
        if hydrogen_total:
            combined["H"] = hydrogen_total
        return combined

    return combine_hydrogen_isotopes(first_counts) == combine_hydrogen_isotopes(second_counts)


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
    return formula_counts_match(formula, molecule_formula(mol))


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
