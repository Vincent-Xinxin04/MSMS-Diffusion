"""MSAnchor components and NIST20-specific molecular graph preparation.

The paper specifies the two-stage objective and the principal training settings,
but does not publish code or several architectural dimensions. Unspecified
implementation choices are recorded in ``MSANCHOR_IMPLEMENTATION`` below.
"""

from __future__ import annotations

import json
import math
import re
import sqlite3
from collections import Counter
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset


ELEMENTS = ("C", "N", "O", "S", "P", "F", "Cl", "Br", "I", "B", "Si", "Se")
FORMULA_ELEMENTS = ("C", "H", "N", "O", "S", "P", "F", "Cl", "Br", "I", "B", "Si", "Se")
ELEMENT_TO_ID = {element: index + 1 for index, element in enumerate(ELEMENTS)}
ID_TO_ELEMENT = {index: element for element, index in ELEMENT_TO_ID.items()}
NUM_ATOM_TYPES = len(ELEMENTS) + 1
NUM_BOND_TYPES = 5  # no bond, single, double, triple, aromatic
NUM_SIDECHAIN_TYPES = len(ELEMENTS)
MAX_PEAKS = 100
MAX_FORMULA_TOKENS = 48
MAX_GRAPH_ATOMS = 128
MAX_SMILES_TOKENS = 192

MSANCHOR_IMPLEMENTATION = {
    "paper_published": {
        "spectrum_peaks": 100,
        "aems_beam_width": 5,
        "stage1_pretrain_steps": 100_000,
        "stage1_finetune_steps": 20_000,
        "stage2_optimizer": "AdamW",
        "stage2_global_batch_size": 40,
        "stage2_learning_rate": 1e-4,
        "stage2_epochs": 100,
        "diffusion_noise_schedule": "cosine, epsilon=0.008",
        "diffusion_temperature": 1.0,
    },
    "not_specified_in_paper": {
        "transformer_width": 256,
        "transformer_layers": 4,
        "transformer_heads": 8,
        "diffusion_steps": 100,
        "atom_vocabulary": ELEMENTS,
        "formula_token_elements": FORMULA_ELEMENTS,
        "stage1_learning_rate": 3e-4,
        "stage1_weight_decay": 1e-4,
        "stage1_batch_size_per_gpu": 128,
        "stage1_optimizer_reset_between_phases": True,
        "stage2_weight_decay": 1e-4,
        "cib_weights": [1e-3, 1e-3],
        "validation_batches_per_epoch": 100,
        "data_workers_per_gpu": 4,
        "precision": "bfloat16 when supported, otherwise float32",
    },
}

TOKEN_RE = re.compile(r"%\d{2}|Cl|Br|Si|Se|\[[^\]]+\]|[A-Z][a-z]?|\d+|.")
FORMULA_RE = re.compile(r"([A-Z][a-z]?)(\d*)")
FORMULA_TOKEN_TO_ID = {"<pad>": 0, "<unk>": 1}
for _element in FORMULA_ELEMENTS:
    FORMULA_TOKEN_TO_ID[_element] = len(FORMULA_TOKEN_TO_ID)
for _digit in "0123456789":
    FORMULA_TOKEN_TO_ID[_digit] = len(FORMULA_TOKEN_TO_ID)


def tokenize_smiles(smiles: str) -> list[str]:
    return TOKEN_RE.findall(smiles)


def parse_formula(formula: str) -> dict[str, int]:
    """Parse a plain neutral molecular formula into heavy-atom counts."""
    counts: dict[str, int] = {}
    cursor = 0
    for match in FORMULA_RE.finditer(formula or ""):
        if match.start() != cursor:
            return {}
        element, number = match.groups()
        if element not in ELEMENT_TO_ID and element != "H":
            return {}
        counts[element] = counts.get(element, 0) + int(number or "1")
        cursor = match.end()
    if cursor != len(formula or ""):
        return {}
    return counts


def formula_token_ids(formula: str) -> list[int]:
    counts = parse_formula(formula)
    tokens: list[str] = []
    for element in FORMULA_ELEMENTS:
        count = counts.get(element, 0)
        if count:
            tokens.append(element)
            if count > 1:
                tokens.extend(str(count))
    if not tokens:
        tokens = ["<unk>"]
    return [FORMULA_TOKEN_TO_ID.get(token, 1) for token in tokens[:MAX_FORMULA_TOKENS]]


def peak_features(peaks: list[list[float]]) -> tuple[list[list[float]], list[int]]:
    clean: list[tuple[float, float]] = []
    for peak in peaks or []:
        if not isinstance(peak, (list, tuple)) or len(peak) < 2:
            continue
        try:
            mz, intensity = float(peak[0]), float(peak[1])
        except (TypeError, ValueError):
            continue
        if math.isfinite(mz) and math.isfinite(intensity) and mz > 0 and intensity >= 0:
            clean.append((mz, intensity))
    clean.sort(key=lambda item: item[1], reverse=True)
    clean = clean[:MAX_PEAKS]
    maximum = max((intensity for _, intensity in clean), default=1.0)
    result = [[mz / 1000.0, intensity / maximum] for mz, intensity in clean]
    mask = [1] * len(result)
    if not result:
        result, mask = [[0.0, 0.0]], [1]
    return result, mask


def load_rdkit():
    try:
        from rdkit import Chem, RDLogger
        from rdkit.Chem.Scaffolds import MurckoScaffold
    except ImportError as exc:
        raise RuntimeError("MSAnchor 数据准备和推理需要 RDKit。") from exc
    RDLogger.DisableLog("rdApp.*")
    return Chem, MurckoScaffold


def _bond_index(bond) -> int:
    from rdkit import Chem

    kind = bond.GetBondType()
    return {
        Chem.BondType.SINGLE: 1,
        Chem.BondType.DOUBLE: 2,
        Chem.BondType.TRIPLE: 3,
        Chem.BondType.AROMATIC: 4,
    }.get(kind, 1)


def aems_from_smiles(smiles: str) -> str:
    """Return a Murcko scaffold with one virtual atom per side-chain bond."""
    Chem, MurckoScaffold = load_rdkit()
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return ""
    scaffold = MurckoScaffold.GetScaffoldForMol(mol)
    if scaffold is None or scaffold.GetNumAtoms() == 0:
        return ""
    match = mol.GetSubstructMatch(scaffold)
    if len(match) != scaffold.GetNumAtoms():
        return ""
    core = set(match)
    editable = Chem.RWMol(scaffold)
    for scaffold_index, molecule_index in enumerate(match):
        atom = mol.GetAtomWithIdx(molecule_index)
        for neighbor in atom.GetNeighbors():
            if neighbor.GetIdx() in core:
                continue
            dummy = Chem.Atom(0)
            editable.AddAtom(dummy)
            editable.AddBond(scaffold_index, editable.GetNumAtoms() - 1, Chem.BondType.SINGLE)
    result = editable.GetMol()
    try:
        Chem.SanitizeMol(result)
        return Chem.MolToSmiles(result, canonical=True, isomericSmiles=False)
    except Exception:
        return ""


def _aems_parts(aems: str):
    """Parse an AEMS string into its real-atom scaffold, anchors and core bonds."""
    Chem, _ = load_rdkit()
    if not aems:
        return None, [], []
    molecule = Chem.MolFromSmiles(aems)
    if molecule is None:
        return None, [], []
    anchors = []
    dummy_indices = [atom.GetIdx() for atom in molecule.GetAtoms() if atom.GetAtomicNum() == 0]
    for dummy_index in dummy_indices:
        dummy = molecule.GetAtomWithIdx(dummy_index)
        if dummy.GetDegree() == 1:
            anchor_index = dummy.GetNeighbors()[0].GetIdx()
            if molecule.GetAtomWithIdx(anchor_index).GetAtomicNum() != 0:
                anchors.append(anchor_index)
    editable = Chem.RWMol(molecule)
    for index in sorted(dummy_indices, reverse=True):
        editable.RemoveAtom(index)
    scaffold = editable.GetMol()
    try:
        Chem.SanitizeMol(scaffold)
    except Exception:
        return None, [], []
    anchors = sorted(set(index - sum(dummy < index for dummy in dummy_indices) for index in anchors))
    return scaffold, anchors, dummy_indices


def _branch_compositions(mol, core_indices: set[int], anchors: set[int]) -> dict[int, list[int]]:
    """Mark element types found in each connected non-scaffold branch."""
    outside = {atom.GetIdx() for atom in mol.GetAtoms()} - core_indices
    unseen = set(outside)
    labels = {anchor: [0] * NUM_SIDECHAIN_TYPES for anchor in anchors}
    while unseen:
        start = unseen.pop()
        component = {start}
        stack = [start]
        while stack:
            current = stack.pop()
            for neighbor in mol.GetAtomWithIdx(current).GetNeighbors():
                index = neighbor.GetIdx()
                if index in unseen:
                    unseen.remove(index)
                    component.add(index)
                    stack.append(index)
        boundary = {
            neighbor.GetIdx()
            for index in component
            for neighbor in mol.GetAtomWithIdx(index).GetNeighbors()
            if neighbor.GetIdx() in core_indices
        }
        composition = [0] * NUM_SIDECHAIN_TYPES
        for index in component:
            element_id = ELEMENT_TO_ID.get(mol.GetAtomWithIdx(index).GetSymbol())
            if element_id:
                composition[element_id - 1] = 1
        for anchor in boundary & anchors:
            labels[anchor] = [max(a, b) for a, b in zip(labels[anchor], composition)]
    return labels


def graph_record(smiles: str, formula: str, aems: str) -> dict[str, Any] | None:
    """Create formula-ordered atom labels and AEMS-locked graph supervision."""
    Chem, _ = load_rdkit()
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    scaffold, anchor_positions, _ = _aems_parts(aems)
    if scaffold is None:
        scaffold, anchor_positions = None, []
        match: tuple[int, ...] = ()
    else:
        match = mol.GetSubstructMatch(scaffold)
        if len(match) != scaffold.GetNumAtoms():
            scaffold, anchor_positions, match = None, [], ()
    core_original = set(match)
    scaffold_original = list(match)
    original_to_node = {original: node for node, original in enumerate(scaffold_original)}
    remaining = sorted(
        (atom.GetIdx() for atom in mol.GetAtoms() if atom.GetIdx() not in core_original),
        key=lambda index: (ELEMENT_TO_ID.get(mol.GetAtomWithIdx(index).GetSymbol(), 0), index),
    )
    atom_order = scaffold_original + remaining
    if len(atom_order) > MAX_GRAPH_ATOMS:
        return None
    original_to_node.update({original: len(scaffold_original) + index for index, original in enumerate(remaining)})
    atom_types = [ELEMENT_TO_ID.get(mol.GetAtomWithIdx(index).GetSymbol(), 0) for index in atom_order]
    if not atom_types or any(atom_type == 0 for atom_type in atom_types):
        return None
    counts = parse_formula(formula)
    observed = Counter(mol.GetAtomWithIdx(index).GetSymbol() for index in range(mol.GetNumAtoms()))
    for element, count in observed.items():
        if counts.get(element, 0) < count:
            return None
    adjacency = [[0] * len(atom_order) for _ in atom_order]
    fixed_adjacency = [[0] * len(atom_order) for _ in atom_order]
    for bond in mol.GetBonds():
        left = original_to_node[bond.GetBeginAtomIdx()]
        right = original_to_node[bond.GetEndAtomIdx()]
        bond_type = _bond_index(bond)
        adjacency[left][right] = adjacency[right][left] = bond_type
        if bond.GetBeginAtomIdx() in core_original and bond.GetEndAtomIdx() in core_original:
            fixed_adjacency[left][right] = fixed_adjacency[right][left] = bond_type
    scaffold_mask = [int(index < len(scaffold_original)) for index in range(len(atom_order))]
    anchor_mask = [0] * len(atom_order)
    anchor_original = set()
    for position in anchor_positions:
        if position < len(scaffold_original):
            node_index = position
            anchor_mask[node_index] = 1
            anchor_original.add(scaffold_original[node_index])
    composition = _branch_compositions(mol, core_original, anchor_original)
    anchor_targets = [[0] * NUM_SIDECHAIN_TYPES for _ in atom_order]
    for original, node_index in original_to_node.items():
        if original in composition:
            anchor_targets[node_index] = composition[original]
    return {
        "atom_types": atom_types,
        "adjacency": adjacency,
        "fixed_adjacency": fixed_adjacency,
        "scaffold_mask": scaffold_mask,
        "anchor_mask": anchor_mask,
        "anchor_targets": anchor_targets,
    }


def formula_graph_inputs(formula: str, aems: str) -> dict[str, Any] | None:
    """Build inference-time atom slots from formula and predicted AEMS only."""
    Chem, _ = load_rdkit()
    counts = parse_formula(formula)
    if not counts:
        return None
    scaffold, anchor_positions, _ = _aems_parts(aems)
    core_atom_types: list[int] = []
    core_bonds: list[list[int]] = []
    if scaffold is not None:
        core_atom_types = [ELEMENT_TO_ID.get(atom.GetSymbol(), 0) for atom in scaffold.GetAtoms()]
        if any(value == 0 for value in core_atom_types):
            return None
        core_bonds = [[0] * len(core_atom_types) for _ in core_atom_types]
        for bond in scaffold.GetBonds():
            left, right = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
            core_bonds[left][right] = core_bonds[right][left] = _bond_index(bond)
    core_counts = Counter(ID_TO_ELEMENT[value] for value in core_atom_types)
    remainder: list[int] = []
    for element in ELEMENTS:
        amount = counts.get(element, 0) - core_counts.get(element, 0)
        if amount < 0:
            return None
        remainder.extend([ELEMENT_TO_ID[element]] * amount)
    n = len(core_atom_types) + len(remainder)
    if n == 0 or n > MAX_GRAPH_ATOMS:
        return None
    atom_types = core_atom_types + remainder
    adjacency = [[0] * n for _ in range(n)]
    fixed_adjacency = [[0] * n for _ in range(n)]
    for i in range(len(core_atom_types)):
        for j in range(len(core_atom_types)):
            adjacency[i][j] = fixed_adjacency[i][j] = core_bonds[i][j]
    scaffold_mask = [1] * len(core_atom_types) + [0] * len(remainder)
    anchor_mask = [0] * n
    for index in anchor_positions:
        if index < len(core_atom_types):
            anchor_mask[index] = 1
    return {
        "atom_types": atom_types,
        "adjacency": adjacency,
        "fixed_adjacency": fixed_adjacency,
        "scaffold_mask": scaffold_mask,
        "anchor_mask": anchor_mask,
        "anchor_targets": [[0] * NUM_SIDECHAIN_TYPES for _ in range(n)],
    }


def records_for_cache(
    train_path: Path,
    validation_path: Path,
    database_path: Path,
    sdf_path: Path,
    *,
    max_molecules_per_split: int | None = None,
) -> dict[str, Any]:
    """Build an indexed cache containing only train and validation molecules."""
    Chem, _ = load_rdkit()
    from src.data_processing.prepare_nist20 import (
        collect_targets,
        iter_json_object,
        recover_target_smiles,
    )

    if not sdf_path.is_file():
        raise FileNotFoundError(f"NIST20 train/validation AEMS 构建需要配对 SDF：{sdf_path}")
    nistno_to_key: dict[str, str] = {}
    id_to_key: dict[str, str] = {}
    for split_path in (train_path, validation_path):
        if max_molecules_per_split is None:
            split_nistno, split_ids, _ = collect_targets(split_path)
        else:
            split_nistno, split_ids = {}, {}
            selected_molecules = 0
            for inchikey, molecule in iter_json_object(split_path):
                selected_molecules += 1
                for spectrum in molecule.get("spectra", []):
                    number = str(spectrum.get("nistno") or "").strip()
                    spectrum_id = str(spectrum.get("id") or "").strip()
                    if number:
                        split_nistno[number] = inchikey
                    if spectrum_id:
                        split_ids[spectrum_id] = inchikey
                if selected_molecules >= max_molecules_per_split:
                    break
        for number, key in split_nistno.items():
            previous = nistno_to_key.setdefault(number, key)
            if previous != key:
                raise RuntimeError(f"NIST20 NISTNO 映射冲突：{number}")
        for spectrum_id, key in split_ids.items():
            previous = id_to_key.setdefault(spectrum_id, key)
            if previous != key:
                raise RuntimeError(f"NIST20 spectrum ID 映射冲突：{spectrum_id}")
    smiles_by_key, recovery_reasons = recover_target_smiles(
        sdf_path, nistno_to_key, id_to_key, progress_desc=None
    )
    wanted_keys = {key.upper() for key in nistno_to_key.values()} | {key.upper() for key in id_to_key.values()}
    missing_keys = wanted_keys - set(smiles_by_key)
    database_path.parent.mkdir(parents=True, exist_ok=True)
    database_path.unlink(missing_ok=True)
    db = sqlite3.connect(database_path)
    try:
        db.execute("PRAGMA journal_mode=OFF")
        db.execute("PRAGMA synchronous=OFF")
        db.execute("CREATE TABLE molecules (id INTEGER PRIMARY KEY, split TEXT, formula TEXT, aems TEXT, graph TEXT)")
        db.execute("CREATE TABLE spectra (id INTEGER PRIMARY KEY, molecule_id INTEGER, peaks TEXT)")
        db.execute("CREATE INDEX spectra_molecule_id ON spectra(molecule_id)")
        db.execute("CREATE INDEX molecules_split ON molecules(split, id)")
        molecule_count = 0
        spectrum_count = 0
        skipped_missing_structure = 0
        skipped_missing_spectra = 0
        skipped_invalid_graph = 0
        for split, path in (("train", train_path), ("validation", validation_path)):
            if not path.is_file():
                raise FileNotFoundError(f"MSAnchor 需要已有的 NIST20 {split} 切分：{path}")
            pending_spectra = []
            split_molecule_count = 0
            for _, molecule in iter_json_object(path):
                inchikey = str(molecule.get("inchikey") or "").upper()
                smiles = molecule.get("smiles") or molecule.get("canonical_smiles") or smiles_by_key.get(inchikey)
                formula = str(molecule.get("formula") or "")
                if not smiles:
                    skipped_missing_structure += 1
                    skipped_missing_spectra += len(molecule.get("spectra", []))
                    continue
                aems = aems_from_smiles(smiles)
                graph = graph_record(smiles, formula, aems)
                if graph is None:
                    skipped_invalid_graph += 1
                    continue
                cursor = db.execute(
                    "INSERT INTO molecules(split, formula, aems, graph) VALUES (?, ?, ?, ?)",
                    (split, formula, aems, json.dumps(graph, separators=(",", ":"))),
                )
                molecule_id = cursor.lastrowid
                for spectrum in molecule.get("spectra", []):
                    features, _ = peak_features(spectrum.get("peaks", []))
                    pending_spectra.append((molecule_id, json.dumps(features, separators=(",", ":"))))
                    spectrum_count += 1
                molecule_count += 1
                split_molecule_count += 1
                if molecule_count % 500 == 0:
                    db.executemany("INSERT INTO spectra(molecule_id, peaks) VALUES (?, ?)", pending_spectra)
                    pending_spectra.clear()
                    db.commit()
                    print(f"MSAnchor 缓存：{split}，{molecule_count:,} 个分子 / {spectrum_count:,} 条谱图", flush=True)
                if max_molecules_per_split is not None and split_molecule_count >= max_molecules_per_split:
                    break
            if pending_spectra:
                db.executemany("INSERT INTO spectra(molecule_id, peaks) VALUES (?, ?)", pending_spectra)
                pending_spectra.clear()
                db.commit()
        db.commit()
        if molecule_count == 0 or spectrum_count == 0:
            raise RuntimeError(
                "NIST20 split 记录未包含可训练 SMILES；需要先由配对 SDF 补全结构索引。"
            )
        db.execute("ANALYZE")
        db.commit()
    finally:
        db.close()
    return {
        "cached_molecules": molecule_count,
        "cached_spectra": spectrum_count,
        "missing_structure_keys": len(missing_keys),
        "skipped_missing_structure_molecules": skipped_missing_structure,
        "skipped_missing_structure_spectra": skipped_missing_spectra,
        "skipped_invalid_graph_molecules": skipped_invalid_graph,
        "structure_recovery_reasons": dict(
            Counter(recovery_reasons.get(key, "unknown") for key in missing_keys)
        ),
    }


class NIST20SQLiteDataset(Dataset):
    def __init__(self, database_path: Path, split: str):
        self.database_path = str(database_path.resolve())
        self.database_uri = Path(self.database_path).as_uri() + "?mode=ro"
        self.split = split
        connection = sqlite3.connect(self.database_uri, uri=True)
        try:
            self.length = connection.execute(
                "SELECT COUNT(*) FROM spectra JOIN molecules ON molecules.id=spectra.molecule_id WHERE molecules.split=?",
                (split,),
            ).fetchone()[0]
            self.indices = [
                row[0]
                for row in connection.execute(
                    "SELECT spectra.id FROM spectra JOIN molecules ON molecules.id=spectra.molecule_id "
                    "WHERE molecules.split=? ORDER BY spectra.id",
                    (split,),
                )
            ]
        finally:
            connection.close()
        self.connection = None

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, index: int) -> dict[str, Any]:
        if self.connection is None:
            self.connection = sqlite3.connect(self.database_uri, uri=True)
            self.connection.execute("PRAGMA query_only=ON")
        row = self.connection.execute(
            "SELECT molecules.formula, molecules.aems, molecules.graph, spectra.peaks "
            "FROM spectra JOIN molecules ON molecules.id=spectra.molecule_id WHERE spectra.id=?",
            (self.indices[index],),
        ).fetchone()
        formula, aems, graph, peaks = row
        return {
            "formula": formula,
            "aems": aems,
            "graph": json.loads(graph),
            "peaks": json.loads(peaks),
        }


def make_vocabulary(dataset: NIST20SQLiteDataset) -> dict[str, int]:
    connection = sqlite3.connect(dataset.database_uri, uri=True)
    try:
        tokens = {
            token
            for (aems,) in connection.execute("SELECT DISTINCT aems FROM molecules WHERE split='train'")
            for token in tokenize_smiles(aems)
        }
    finally:
        connection.close()
    ordered = ["<pad>", "<bos>", "<eos>", "<unk>", "<empty>"] + sorted(tokens)
    return {token: index for index, token in enumerate(ordered)}


def collate_stage1(rows: list[dict[str, Any]], vocabulary: dict[str, int]) -> dict[str, torch.Tensor]:
    batch = len(rows)
    formula = torch.zeros(batch, MAX_FORMULA_TOKENS, dtype=torch.long)
    formula_mask = torch.zeros_like(formula, dtype=torch.bool)
    peaks = torch.zeros(batch, MAX_PEAKS, 2, dtype=torch.float32)
    peak_mask = torch.zeros(batch, MAX_PEAKS, dtype=torch.bool)
    targets = torch.zeros(batch, MAX_SMILES_TOKENS, dtype=torch.long)
    target_mask = torch.zeros_like(targets, dtype=torch.bool)
    pad = vocabulary["<pad>"]
    for index, row in enumerate(rows):
        fids = formula_token_ids(row["formula"])
        formula[index, : len(fids)] = torch.tensor(fids)
        formula_mask[index, : len(fids)] = True
        values = row["peaks"][:MAX_PEAKS]
        if values:
            peaks[index, : len(values)] = torch.tensor(values, dtype=torch.float32)
            peak_mask[index, : len(values)] = True
        sequence = tokenize_smiles(row["aems"]) if row["aems"] else ["<empty>"]
        ids = [vocabulary["<bos>"]] + [vocabulary.get(token, vocabulary["<unk>"]) for token in sequence]
        ids = ids[: MAX_SMILES_TOKENS - 1] + [vocabulary["<eos>"]]
        targets[index, : len(ids)] = torch.tensor(ids)
        target_mask[index, : len(ids)] = True
    return {
        "formula": formula,
        "formula_mask": formula_mask,
        "peaks": peaks,
        "peak_mask": peak_mask,
        "targets": targets,
        "target_mask": target_mask,
    }


def collate_graph(rows: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
    batch = len(rows)
    max_nodes = max(len(row["graph"]["atom_types"]) for row in rows)
    max_nodes = min(max_nodes, MAX_GRAPH_ATOMS)
    formula = torch.zeros(batch, MAX_FORMULA_TOKENS, dtype=torch.long)
    formula_mask = torch.zeros_like(formula, dtype=torch.bool)
    peaks = torch.zeros(batch, MAX_PEAKS, 2, dtype=torch.float32)
    peak_mask = torch.zeros(batch, MAX_PEAKS, dtype=torch.bool)
    atom_types = torch.zeros(batch, max_nodes, dtype=torch.long)
    adjacency = torch.zeros(batch, max_nodes, max_nodes, dtype=torch.long)
    fixed_adjacency = torch.zeros_like(adjacency)
    scaffold_mask = torch.zeros(batch, max_nodes, dtype=torch.bool)
    anchor_mask = torch.zeros(batch, max_nodes, dtype=torch.bool)
    anchor_targets = torch.zeros(batch, max_nodes, NUM_SIDECHAIN_TYPES, dtype=torch.float32)
    node_mask = torch.zeros(batch, max_nodes, dtype=torch.bool)
    for index, row in enumerate(rows):
        fids = formula_token_ids(row["formula"])
        formula[index, : len(fids)] = torch.tensor(fids)
        formula_mask[index, : len(fids)] = True
        values = row["peaks"][:MAX_PEAKS]
        peaks[index, : len(values)] = torch.tensor(values, dtype=torch.float32)
        peak_mask[index, : len(values)] = True
        graph = row["graph"]
        n = min(len(graph["atom_types"]), max_nodes)
        atom_types[index, :n] = torch.tensor(graph["atom_types"][:n])
        adjacency[index, :n, :n] = torch.tensor(graph["adjacency"][:n][:n])
        fixed_adjacency[index, :n, :n] = torch.tensor(graph["fixed_adjacency"][:n][:n])
        scaffold_mask[index, :n] = torch.tensor(graph["scaffold_mask"][:n], dtype=torch.bool)
        anchor_mask[index, :n] = torch.tensor(graph["anchor_mask"][:n], dtype=torch.bool)
        anchor_targets[index, :n] = torch.tensor(graph["anchor_targets"][:n], dtype=torch.float32)
        node_mask[index, :n] = True
    pair_mask = node_mask[:, :, None] & node_mask[:, None, :]
    valid_edges = torch.triu(pair_mask, diagonal=1)
    return {
        "formula": formula,
        "formula_mask": formula_mask,
        "peaks": peaks,
        "peak_mask": peak_mask,
        "atom_types": atom_types,
        "adjacency": adjacency,
        "fixed_adjacency": fixed_adjacency,
        "scaffold_mask": scaffold_mask,
        "anchor_mask": anchor_mask,
        "anchor_targets": anchor_targets,
        "node_mask": node_mask,
        "valid_edges": valid_edges,
    }


class SpectrumEncoder(nn.Module):
    def __init__(self, width: int = 256, layers: int = 4, heads: int = 8):
        super().__init__()
        self.width = width
        self.formula_embedding = nn.Embedding(len(FORMULA_TOKEN_TO_ID), width, padding_idx=0)
        self.peak_projection = nn.Sequential(nn.Linear(2, width), nn.GELU(), nn.Linear(width, width))
        self.modality = nn.Embedding(2, width)
        self.position = nn.Embedding(MAX_FORMULA_TOKENS + MAX_PEAKS, width)
        layer = nn.TransformerEncoderLayer(width, heads, width * 4, 0.1, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(width)

    def forward(self, formula: torch.Tensor, formula_mask: torch.Tensor, peaks: torch.Tensor, peak_mask: torch.Tensor):
        batch = formula.shape[0]
        f_length = formula.shape[1]
        p_length = peaks.shape[1]
        f = self.formula_embedding(formula) + self.modality.weight[0]
        p = self.peak_projection(peaks) + self.modality.weight[1]
        position = self.position(torch.arange(f_length + p_length, device=formula.device))[None]
        tokens = torch.cat((f, p), dim=1) + position
        mask = torch.cat((formula_mask, peak_mask), dim=1)
        encoded = self.norm(self.encoder(tokens, src_key_padding_mask=~mask))
        pooled = (encoded * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True).clamp_min(1)
        return encoded, mask, pooled


class AEMSTransformer(nn.Module):
    def __init__(self, vocabulary: dict[str, int], width: int = 256, layers: int = 4, heads: int = 8):
        super().__init__()
        self.vocabulary = vocabulary
        self.tokens = [token for token, _ in sorted(vocabulary.items(), key=lambda item: item[1])]
        self.pad = vocabulary["<pad>"]
        self.bos = vocabulary["<bos>"]
        self.eos = vocabulary["<eos>"]
        self.unk = vocabulary["<unk>"]
        self.width = width
        self.encoder = SpectrumEncoder(width, layers, heads)
        self.decoder_embedding = nn.Embedding(len(vocabulary), width, padding_idx=self.pad)
        self.decoder_position = nn.Embedding(MAX_SMILES_TOKENS, width)
        decoder_layer = nn.TransformerDecoderLayer(width, heads, width * 4, 0.1, batch_first=True, norm_first=True)
        self.decoder = nn.TransformerDecoder(decoder_layer, layers)
        self.output = nn.Linear(width, len(vocabulary))

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        memory, memory_mask, _ = self.encoder(
            batch["formula"], batch["formula_mask"], batch["peaks"], batch["peak_mask"]
        )
        targets = batch["targets"][:, :-1]
        length = targets.shape[1]
        embedded = self.decoder_embedding(targets) + self.decoder_position(torch.arange(length, device=targets.device))[None]
        causal = torch.triu(torch.ones(length, length, device=targets.device, dtype=torch.bool), diagonal=1)
        hidden = self.decoder(
            embedded,
            memory,
            tgt_mask=causal,
            tgt_key_padding_mask=targets.eq(self.pad),
            memory_key_padding_mask=~memory_mask,
        )
        return self.output(hidden)

    @torch.no_grad()
    def beam_search(self, formula: str, peaks: list[list[float]], *, beam_width: int = 5, max_length: int = 160):
        return self.beam_search_batch(
            [{"formula": formula, "peaks": peaks}],
            beam_width=beam_width,
            max_length=max_length,
        )[0]

    @torch.no_grad()
    def beam_search_batch(
        self,
        rows: list[dict[str, Any]],
        *,
        beam_width: int = 5,
        max_length: int = 160,
    ) -> list[list[tuple[str, float]]]:
        """Decode several spectra together to keep GPU batches full."""
        self.eval()
        prepared = []
        limits = []
        for row in rows:
            feature_rows, _ = peak_features(row.get("peaks", []))
            prepared.append({"formula": str(row.get("formula") or ""), "peaks": feature_rows, "aems": ""})
            atom_count = sum(parse_formula(str(row.get("formula") or "")).values()) - parse_formula(str(row.get("formula") or "")).get("H", 0)
            limits.append(min(max_length, max(48, int(atom_count * 2.5 + 32))))
        batch = collate_stage1(prepared, self.vocabulary)
        device = next(self.parameters()).device
        batch = {key: value.to(device) for key, value in batch.items()}
        memory, memory_mask, _ = self.encoder(batch["formula"], batch["formula_mask"], batch["peaks"], batch["peak_mask"])
        beams: list[list[tuple[list[int], float, bool]]] = [
            [([self.bos], 0.0, False)] for _ in rows
        ]
        for step in range(max(limits, default=0)):
            active: list[tuple[int, list[int], float]] = []
            expanded = [[item for item in sample if item[2]] for sample in beams]
            for row_index, sample_beams in enumerate(beams):
                if step >= limits[row_index]:
                    expanded[row_index].extend(item for item in sample_beams if not item[2])
                    continue
                active.extend((row_index, sequence, score) for sequence, score, finished in sample_beams if not finished)
            if not active:
                break
            sequence_length = max(len(item[1]) for item in active)
            targets = torch.full((len(active), sequence_length), self.pad, dtype=torch.long, device=device)
            row_indices = torch.tensor([item[0] for item in active], dtype=torch.long, device=device)
            last_positions = []
            for index, (_, sequence, _) in enumerate(active):
                targets[index, : len(sequence)] = torch.tensor(sequence, dtype=torch.long, device=device)
                last_positions.append(len(sequence) - 1)
            embedded = self.decoder_embedding(targets) + self.decoder_position(torch.arange(sequence_length, device=device))[None]
            causal = torch.triu(torch.ones(sequence_length, sequence_length, device=device, dtype=torch.bool), diagonal=1)
            hidden = self.decoder(
                embedded,
                memory.index_select(0, row_indices),
                tgt_mask=causal,
                tgt_key_padding_mask=targets.eq(self.pad),
                memory_key_padding_mask=~memory_mask.index_select(0, row_indices),
            )
            last = torch.tensor(last_positions, dtype=torch.long, device=device)
            logits = self.output(hidden[torch.arange(len(active), device=device), last])
            log_probs = F.log_softmax(logits, dim=-1)
            log_probs[:, self.pad] = -torch.inf
            log_probs[:, self.bos] = -torch.inf
            log_probs[:, self.unk] = -torch.inf
            for active_index, (row_index, sequence, score) in enumerate(active):
                values, token_ids = torch.topk(log_probs[active_index], k=min(beam_width, log_probs.shape[-1]))
                for value, token_id in zip(values.tolist(), token_ids.tolist()):
                    expanded[row_index].append((sequence + [token_id], score + value, token_id == self.eos))
            for row_index, sample_beams in enumerate(expanded):
                beams[row_index] = sorted(
                    sample_beams,
                    key=lambda item: item[1] / max(1, len(item[0]) - 1),
                    reverse=True,
                )[:beam_width]
        output = []
        for sample_beams in beams:
            candidates = []
            for sequence, score, _ in sample_beams:
                tokens = [self.tokens[index] for index in sequence[1:] if index != self.eos]
                smiles = "" if tokens == ["<empty>"] else "".join(tokens)
                candidates.append((smiles, score))
            output.append(candidates)
        return output


class CIB(nn.Module):
    """Scaffold-conditioned spectral gates with Gaussian information penalties."""
    def __init__(self, width: int):
        super().__init__()
        self.gate = nn.Sequential(nn.Linear(width * 2, width), nn.GELU(), nn.Linear(width, 1))
        self.noise = nn.Sequential(nn.Linear(width * 2, width), nn.GELU(), nn.Linear(width, width * 2))
        self.scaffold_noise = nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Linear(width, width * 2))

    @staticmethod
    def gaussian_kl(parameters: torch.Tensor) -> torch.Tensor:
        mu, log_sigma = parameters.chunk(2, dim=-1)
        log_sigma = log_sigma.clamp(-5.0, 3.0)
        return 0.5 * (mu.square() + torch.exp(2 * log_sigma) - 1 - 2 * log_sigma).mean()

    def forward(self, tokens: torch.Tensor, token_mask: torch.Tensor, scaffold: torch.Tensor):
        context = scaffold[:, None, :].expand(-1, tokens.shape[1], -1)
        logits = self.gate(torch.cat((tokens, context), dim=-1)).squeeze(-1)
        probability = logits.sigmoid() * token_mask
        if self.training:
            classes = torch.stack((logits, -logits), dim=-1)
            gate = F.gumbel_softmax(classes, tau=1.0, hard=True, dim=-1)[..., 0]
        else:
            gate = probability
        parameters = self.noise(torch.cat((tokens, context), dim=-1))
        mu, log_sigma = parameters.chunk(2, dim=-1)
        sigma = log_sigma.clamp(-5.0, 3.0).exp()
        noise = mu + sigma * torch.randn_like(mu) if self.training else mu
        compressed = gate[..., None] * tokens + (1 - gate[..., None]) * noise
        compressed = compressed * token_mask[..., None]
        scaffold_parameters = self.scaffold_noise(scaffold)
        kl1 = self.gaussian_kl(parameters[token_mask]) if token_mask.any() else tokens.new_zeros(())
        kl2 = self.gaussian_kl(scaffold_parameters)
        pooled = compressed.sum(1) / token_mask.sum(1, keepdim=True).clamp_min(1)
        return compressed, pooled, kl1, kl2, probability


class EdgeAwareLayer(nn.Module):
    def __init__(self, width: int, heads: int):
        super().__init__()
        self.heads = heads
        self.head_width = width // heads
        self.qkv = nn.Linear(width, width * 3)
        self.edge_bias = nn.Embedding(NUM_BOND_TYPES, heads)
        self.output = nn.Linear(width, width)
        self.norm1 = nn.LayerNorm(width)
        self.norm2 = nn.LayerNorm(width)
        self.ffn = nn.Sequential(nn.Linear(width, width * 4), nn.GELU(), nn.Dropout(0.1), nn.Linear(width * 4, width))
        self.dropout = nn.Dropout(0.1)

    def forward(self, hidden: torch.Tensor, adjacency: torch.Tensor, node_mask: torch.Tensor) -> torch.Tensor:
        batch, nodes, width = hidden.shape
        q, k, v = self.qkv(self.norm1(hidden)).reshape(batch, nodes, 3, self.heads, self.head_width).unbind(2)
        q, k, v = (x.transpose(1, 2) for x in (q, k, v))
        scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(self.head_width)
        scores = scores + self.edge_bias(adjacency).permute(0, 3, 1, 2)
        scores = scores.masked_fill(~node_mask[:, None, None, :], torch.finfo(scores.dtype).min)
        attention = torch.softmax(scores, dim=-1)
        attended = torch.matmul(attention, v).transpose(1, 2).reshape(batch, nodes, width)
        hidden = hidden + self.dropout(self.output(attended))
        hidden = hidden + self.dropout(self.ffn(self.norm2(hidden)))
        return hidden * node_mask[..., None]


class MSAnchorDiffusion(nn.Module):
    def __init__(self, width: int = 256, layers: int = 4, heads: int = 8):
        super().__init__()
        self.width = width
        self.spectrum = SpectrumEncoder(width, layers, heads)
        self.atom_embedding = nn.Embedding(NUM_ATOM_TYPES, width, padding_idx=0)
        self.scaffold_embedding = nn.Embedding(2, width)
        self.anchor_embedding = nn.Embedding(2, width)
        self.fixed_bond_embedding = nn.Embedding(NUM_BOND_TYPES, width, padding_idx=0)
        self.noisy_bond_embedding = nn.Embedding(NUM_BOND_TYPES, width, padding_idx=0)
        self.time_mlp = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width))
        self.cib = CIB(width)
        self.scaffold_layers = nn.ModuleList([EdgeAwareLayer(width, heads) for _ in range(2)])
        self.layers = nn.ModuleList([EdgeAwareLayer(width, heads) for _ in range(layers)])
        self.compose_head = nn.Sequential(nn.Linear(width * 2, width), nn.GELU(), nn.Linear(width, NUM_SIDECHAIN_TYPES))
        self.compose_embedding = nn.Linear(NUM_SIDECHAIN_TYPES, width, bias=False)
        self.edge_head = nn.Sequential(nn.Linear(width * 3, width), nn.GELU(), nn.Linear(width, NUM_BOND_TYPES))

    def _time_embedding(self, timesteps: torch.Tensor) -> torch.Tensor:
        half = self.width // 2
        frequencies = torch.exp(torch.arange(half, device=timesteps.device) * (-math.log(10000.0) / max(1, half - 1)))
        angles = timesteps.float()[:, None] * frequencies[None]
        embedding = torch.cat((angles.sin(), angles.cos()), dim=-1)
        if embedding.shape[-1] < self.width:
            embedding = F.pad(embedding, (0, self.width - embedding.shape[-1]))
        return self.time_mlp(embedding)

    def forward(self, batch: dict[str, torch.Tensor], noisy_adjacency: torch.Tensor, timesteps: torch.Tensor):
        spectrum_tokens, spectrum_mask, _ = self.spectrum(
            batch["formula"], batch["formula_mask"], batch["peaks"], batch["peak_mask"]
        )
        scaffold_nodes = (
            self.atom_embedding(batch["atom_types"])
            + self.scaffold_embedding(batch["scaffold_mask"].long())
            + self.anchor_embedding(batch["anchor_mask"].long())
        )
        scaffold_nodes = scaffold_nodes * batch["scaffold_mask"][..., None]
        for layer in self.scaffold_layers:
            scaffold_nodes = layer(scaffold_nodes, batch["fixed_adjacency"], batch["scaffold_mask"])
        scaffold_count = batch["scaffold_mask"].sum(1, keepdim=True)
        scaffold_context = scaffold_nodes.sum(1) / scaffold_count.clamp_min(1)
        time = self._time_embedding(timesteps)
        compressed, spectral_context, kl1, kl2, _ = self.cib(spectrum_tokens, spectrum_mask, scaffold_context)
        context = spectral_context + time
        node = (
            self.atom_embedding(batch["atom_types"])
            + self.scaffold_embedding(batch["scaffold_mask"].long())
            + self.anchor_embedding(batch["anchor_mask"].long())
            + self.fixed_bond_embedding(batch["fixed_adjacency"]).sum(2) / batch["node_mask"].sum(1)[:, None, None].clamp_min(1)
            + context[:, None, :]
        )
        node = node + self.noisy_bond_embedding(noisy_adjacency).sum(2) / batch["node_mask"].sum(1)[:, None, None].clamp_min(1)
        for layer in self.layers:
            node = layer(node, noisy_adjacency, batch["node_mask"])
        condition = context[:, None, :].expand(-1, node.shape[1], -1)
        composition_logits = self.compose_head(torch.cat((node, condition), dim=-1))
        composition = composition_logits.sigmoid() * batch["anchor_mask"][..., None]
        node = node + self.compose_embedding(composition)
        left = node[:, :, None, :].expand(-1, -1, node.shape[1], -1)
        right = node[:, None, :, :].expand(-1, node.shape[1], -1, -1)
        pair = torch.cat((left + right, (left - right).abs(), left * right), dim=-1)
        edge_logits = self.edge_head(pair)
        valid = batch["node_mask"]
        edge_logits = edge_logits.masked_fill(~(valid[:, :, None] & valid[:, None, :])[..., None], 0)
        return edge_logits, composition_logits, kl1, kl2


class CategoricalGraphDiffusion:
    """Categorical edge diffusion with a cosine schedule and empirical prior."""
    def __init__(self, prior: torch.Tensor, steps: int = 100, epsilon: float = 0.008, temperature: float = 1.0):
        self.steps = steps
        self.temperature = temperature
        # Keep the schedule and empirical prior on CPU. They are small and are
        # moved to the model/data device by _device() when used. Inference
        # checkpoints are loaded with map_location=device, so without this
        # normalization the prior may be CUDA-resident while eye()/alpha_bar
        # remain on CPU, causing a device mismatch during construction.
        prior = prior.detach().to(device="cpu", dtype=torch.float32)
        values = torch.arange(steps + 1, dtype=torch.float64) / steps
        alpha_bar = torch.cos(((values + epsilon) / (1 + epsilon)) * math.pi / 2).square()
        alpha_bar = alpha_bar / alpha_bar[0]
        self.alpha_bar = alpha_bar.float()
        self.prior = prior / prior.sum().clamp_min(1e-12)
        self.qbar = torch.stack([
            alpha * torch.eye(NUM_BOND_TYPES) + (1 - alpha) * self.prior[None, :].expand(NUM_BOND_TYPES, -1)
            for alpha in self.alpha_bar
        ])
        transitions = [torch.eye(NUM_BOND_TYPES)]
        for timestep in range(1, steps + 1):
            ratio = self.alpha_bar[timestep] / self.alpha_bar[timestep - 1].clamp_min(1e-12)
            transition = ratio * torch.eye(NUM_BOND_TYPES) + (1 - ratio) * self.prior[None, :].expand(NUM_BOND_TYPES, -1)
            transitions.append(transition)
        self.transitions = torch.stack(transitions)

    def _device(self, device: torch.device):
        return self.qbar.to(device), self.transitions.to(device), self.prior.to(device)

    def corrupt(self, clean: torch.Tensor, timesteps: torch.Tensor, fixed_mask: torch.Tensor) -> torch.Tensor:
        qbar, _, _ = self._device(clean.device)
        batch, nodes, _ = clean.shape
        tables = qbar[timesteps]
        selected = torch.gather(
            tables[:, None, None, :, :].expand(-1, nodes, nodes, -1, -1),
            -2,
            clean[..., None, None].expand(-1, -1, -1, 1, NUM_BOND_TYPES),
        ).squeeze(-2)
        output = torch.multinomial(selected.reshape(-1, NUM_BOND_TYPES), 1).reshape(batch, nodes, nodes)
        output = torch.triu(output, diagonal=1)
        output = output + output.transpose(1, 2)
        output[fixed_mask] = clean[fixed_mask]
        return output

    @torch.no_grad()
    def sample(
        self,
        model: MSAnchorDiffusion,
        batch: dict[str, torch.Tensor],
        fixed_mask: torch.Tensor,
        *,
        generator: torch.Generator | None = None,
    ):
        qbar, transitions, prior = self._device(batch["atom_types"].device)
        batch_size, nodes = batch["atom_types"].shape
        edge_mask = torch.triu(batch["node_mask"][:, :, None] & batch["node_mask"][:, None, :], diagonal=1)
        current = torch.multinomial(
            prior.expand(batch_size * nodes * nodes, -1), 1, generator=generator
        ).reshape(batch_size, nodes, nodes)
        current = torch.triu(current, diagonal=1)
        current = current + current.transpose(1, 2)
        current[fixed_mask] = batch["fixed_adjacency"][fixed_mask]
        last_score = torch.zeros(batch_size, device=current.device)
        for timestep in range(self.steps, 0, -1):
            times = torch.full((batch_size,), timestep, device=current.device, dtype=torch.long)
            logits, _, _, _ = model(batch, current, times)
            logits = (logits + 1e-9).clamp_min(-30) / self.temperature
            probs_x0 = torch.softmax(logits, dim=-1)
            previous_transition = transitions[timestep]
            qbar_previous = qbar[timestep - 1]
            qbar_current = qbar[timestep]
            observed = current.clamp(0, NUM_BOND_TYPES - 1)
            # posterior[candidate clean, previous state | current state]
            posterior_all = (
                qbar_previous[:, :, None] * previous_transition[None, :, :]
                / qbar_current[:, None, :].clamp_min(1e-12)
            )
            posterior_observed = posterior_all[:, :, observed].permute(2, 3, 4, 0, 1)
            probs_previous = (probs_x0[..., :, None] * posterior_observed).sum(-2)
            probs_previous = probs_previous / probs_previous.sum(-1, keepdim=True).clamp_min(1e-12)
            draw = torch.multinomial(
                probs_previous.reshape(-1, NUM_BOND_TYPES), 1, generator=generator
            ).reshape(batch_size, nodes, nodes)
            draw = torch.triu(draw, diagonal=1)
            current = draw + draw.transpose(1, 2)
            current[fixed_mask] = batch["fixed_adjacency"][fixed_mask]
            if timestep == 1:
                score_mask = edge_mask & ~fixed_mask
                log_prob = torch.log_softmax(logits, -1).gather(-1, current[..., None]).squeeze(-1)
                last_score = (log_prob * score_mask).sum(dim=(1, 2))
        return current, last_score


def make_fixed_pair_mask(batch: dict[str, torch.Tensor]) -> torch.Tensor:
    return batch["scaffold_mask"][:, :, None] & batch["scaffold_mask"][:, None, :]


def estimate_bond_prior(dataset: NIST20SQLiteDataset) -> torch.Tensor:
    counts = torch.ones(NUM_BOND_TYPES, dtype=torch.float64)
    connection = sqlite3.connect(dataset.database_uri, uri=True)
    try:
        graph_rows = connection.execute(
            "SELECT graph FROM molecules WHERE split='train' ORDER BY id"
        )
        for (graph_json,) in graph_rows:
            graph = json.loads(graph_json)
            adjacency = graph["adjacency"]
            for i in range(len(adjacency)):
                for j in range(i + 1, len(adjacency)):
                    counts[adjacency[i][j]] += 1
    finally:
        connection.close()
    return (counts / counts.sum()).float()
