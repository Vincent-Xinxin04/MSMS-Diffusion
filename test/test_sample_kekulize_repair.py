import torch
from rdkit import Chem

from src.analysis.rdkit_functions import (
    DEFAULT_ATOM_TYPES,
    graph_to_mol_with_diagnostics,
    matches_formula,
)
from src.sample import _apply_sampling_temperature, _repair_invalid_graph_for_formula


def _one_hot_atoms(elements: list[str]) -> torch.Tensor:
    idx = [DEFAULT_ATOM_TYPES.index(el) for el in elements]
    return torch.nn.functional.one_hot(
        torch.tensor(idx, dtype=torch.long), num_classes=len(DEFAULT_ATOM_TYPES)
    ).float()


def _one_hot_edges(n: int, pairs: list[tuple[int, int, int]]) -> torch.Tensor:
    mat = torch.zeros((n, n), dtype=torch.long)
    for i, j, bt in pairs:
        mat[i, j] = bt
        mat[j, i] = bt
    return torch.nn.functional.one_hot(mat, num_classes=5).float()


def test_repair_stray_non_ring_aromatic_bond_to_toluene():
    # Benzene ring (0..5) + methyl carbon 6 attached via stray aromatic bond (0, 6)
    atoms = _one_hot_atoms(["C"] * 7)
    pairs = [
        (0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 4, 4), (4, 5, 4), (5, 0, 4),
        (0, 6, 4),  # stray non-ring aromatic bond -> causes KekulizeException
    ]
    edges = _one_hot_edges(7, pairs)
    mol0, diag0 = graph_to_mol_with_diagnostics(atoms, edges, DEFAULT_ATOM_TYPES, target_formula="C7H8")
    assert mol0 is None
    assert diag0["error_type"] in ("KekulizeException", "AtomKekulizeException")

    # Posterior gives high prob to SINGLE (1) as the non-aromatic alternative on (0, 6)
    probs = torch.full((7, 7, 5), 0.01)
    probs[:, :, 0] = 0.96
    for i, j, bt in pairs:
        probs[i, j] = torch.tensor([0.01, 0.02, 0.01, 0.01, 0.95])
        probs[j, i] = probs[i, j]
    probs[0, 6] = torch.tensor([0.02, 0.40, 0.02, 0.01, 0.55])
    probs[6, 0] = probs[0, 6]

    repaired, diag, rep_edges, tested = _repair_invalid_graph_for_formula(
        atoms, edges, probs, DEFAULT_ATOM_TYPES, "C7H8", True, decode_diagnostic=diag0
    )
    assert repaired is not None
    assert matches_formula(repaired, "C7H8")
    assert Chem.MolToSmiles(repaired, canonical=True) == "Cc1ccccc1"
    assert tested >= 1


def test_repair_open_aromatic_chain_missing_closure_to_benzene():
    # Benzene ring missing closure bond (5, 0) -> open aromatic chain causes KekulizeException
    atoms = _one_hot_atoms(["C"] * 6)
    pairs = [(0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 4, 4), (4, 5, 4)]
    edges = _one_hot_edges(6, pairs)
    mol0, diag0 = graph_to_mol_with_diagnostics(atoms, edges, DEFAULT_ATOM_TYPES, target_formula="C6H6")
    assert mol0 is None
    assert diag0["error_type"] in ("KekulizeException", "AtomKekulizeException")

    probs = torch.full((6, 6, 5), 0.01)
    probs[:, :, 0] = 0.96
    for i, j, bt in pairs:
        probs[i, j] = torch.tensor([0.01, 0.02, 0.01, 0.01, 0.95])
        probs[j, i] = probs[i, j]
    # On missing closure bond (5, 0), NO_BOND=0.52 and AROMATIC=0.45
    probs[5, 0] = torch.tensor([0.52, 0.01, 0.01, 0.01, 0.45])
    probs[0, 5] = probs[5, 0]

    repaired, diag, rep_edges, tested = _repair_invalid_graph_for_formula(
        atoms, edges, probs, DEFAULT_ATOM_TYPES, "C6H6", True, decode_diagnostic=diag0
    )
    assert repaired is not None
    assert matches_formula(repaired, "C6H6")
    assert Chem.MolToSmiles(repaired, canonical=True) == "c1ccccc1"
    assert tested >= 1


def test_repair_overvalent_carbon_to_ethane():
    # C0 connected to C1 via TRIPLE and C2 via DOUBLE (C0 valence = 5 -> AtomValenceException)
    atoms = _one_hot_atoms(["C", "C", "C"])
    pairs = [(0, 1, 3), (0, 2, 2)]
    edges = _one_hot_edges(3, pairs)
    mol0, diag0 = graph_to_mol_with_diagnostics(atoms, edges, DEFAULT_ATOM_TYPES, target_formula="C3H4")
    assert mol0 is None
    assert diag0["error_type"] == "AtomValenceException"

    probs = torch.full((3, 3, 5), 0.01)
    probs[:, :, 0] = 0.96
    probs[0, 1] = torch.tensor([0.01, 0.05, 0.05, 0.88, 0.01])
    probs[1, 0] = probs[0, 1]
    probs[0, 2] = torch.tensor([0.01, 0.44, 0.53, 0.01, 0.01])
    probs[2, 0] = probs[0, 2]

    repaired, diag, rep_edges, tested = _repair_invalid_graph_for_formula(
        atoms, edges, probs, DEFAULT_ATOM_TYPES, "C3H4", True, decode_diagnostic=diag0
    )
    assert repaired is not None
    assert matches_formula(repaired, "C3H4")
    assert Chem.MolToSmiles(repaired, canonical=True) == "C#CC"
    assert tested >= 1


def test_mid_sampling_temperature_increases_entropy_and_preserves_simplex():
    probs = torch.tensor([[[[0.85, 0.10, 0.03, 0.01, 0.01]]]])
    same = _apply_sampling_temperature(probs, 1.0)
    assert torch.allclose(same, probs, atol=1e-7)

    wider = _apply_sampling_temperature(probs, 1.15)
    assert torch.allclose(wider.sum(dim=-1), torch.ones(1, 1, 1), atol=1e-6)
    ent0 = -(probs * probs.log()).sum().item()
    ent1 = -(wider * wider.log()).sum().item()
    assert ent1 > ent0
    assert wider[0, 0, 0, 0] < probs[0, 0, 0, 0]
