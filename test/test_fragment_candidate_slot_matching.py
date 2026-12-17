import numpy as np
import torch

from src.models.fragment_relation_encoder import (
    FragmentRelationEncoder,
    _batched_candidate_local_losses,
    fragment_relation_loss,
    _injective_candidate_slot_marginal,
)
from src.datasets.condition_vocab import FORMULA_ATOM_TYPES


def test_single_candidate_marginal_matches_existing_choice_marginal():
    losses = torch.tensor([[0.3, 1.1, 0.7, 2.0]], requires_grad=True)
    choice = torch.tensor([0.1, 0.4, 0.2, 0.3], requires_grad=True)
    actual, posterior = _injective_candidate_slot_marginal(losses, choice)
    expected = -torch.logsumexp(choice.log() - losses[0], dim=0)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(posterior.sum(), torch.tensor(1.0))
    actual.backward()
    assert torch.isfinite(losses.grad).all()
    assert torch.isfinite(choice.grad).all()


def test_injective_slot_marginal_is_invariant_to_candidate_and_slot_order():
    losses = torch.tensor([[0.1, 1.8, 2.1, 0.9], [1.7, 0.2, 0.8, 2.0]])
    choice = torch.tensor([0.2, 0.3, 0.1, 0.4])
    reference, _ = _injective_candidate_slot_marginal(losses, choice)

    candidate_order = torch.tensor([1, 0])
    slot_order = torch.tensor([2, 0, 3, 1])
    reordered, posterior = _injective_candidate_slot_marginal(
        losses[candidate_order][:, slot_order], choice[slot_order]
    )
    torch.testing.assert_close(reference, reordered)
    torch.testing.assert_close(posterior.sum(-1), torch.ones(2))


def test_injective_assignment_does_not_assign_candidates_to_the_same_slot():
    losses = torch.tensor([[0.0, 7.0, 7.0, 7.0], [0.0, 7.0, 7.0, 7.0]])
    choice = torch.full((4,), 0.25)
    _, posterior = _injective_candidate_slot_marginal(losses, choice)
    assert torch.all(posterior.sum(0) <= 1.0 + 1e-6)
    assert torch.allclose(posterior.sum(), torch.tensor(2.0))


def test_local_active_loss_supervises_mapped_and_unmapped_rows():
    batch_size, peaks, slots, local_nodes, parent_nodes = 1, 1, 4, 4, 2
    bond_dim, atom_types = 4, 4
    active = torch.full((batch_size, peaks, slots, local_nodes), 0.5, requires_grad=True)
    mapping_logits = torch.zeros(batch_size, peaks, slots, local_nodes, parent_nodes)
    local_bond_logits = torch.zeros(
        batch_size, peaks, slots, local_nodes, local_nodes, bond_dim
    )
    local_atom_logits = torch.zeros(batch_size, peaks, slots, local_nodes, atom_types)
    prediction = {
        "local_active": active,
        "mapping_logits": mapping_logits,
        "local_bond_logits": local_bond_logits,
        "local_atom_logits": local_atom_logits,
    }
    parent_edges = torch.zeros(parent_nodes, parent_nodes, bond_dim)
    parent_edges[..., 0] = 1
    parent_edges[0, 1] = parent_edges[1, 0] = torch.tensor([0.0, 1.0, 0.0, 0.0])
    parent_atom_types = torch.eye(atom_types)[:parent_nodes]
    mapping_scores = np.zeros((batch_size, peaks, slots, local_nodes, parent_nodes))
    mapping_scores[0, 0, 0, 0, 0] = 10
    mapping_scores[0, 0, 0, 1, 1] = 10
    activity_cpu = active.detach().numpy().copy()
    active_weights = torch.ones(1, slots, local_nodes)

    *_, active_losses = _batched_candidate_local_losses(
        prediction,
        parent_edges,
        parent_atom_types,
        0,
        [0],
        0.5,
        mapping_scores,
        activity_cpu,
        active_weights,
        [[0, 1]],
        0.5,
        0.0,
        False,
    )
    active_losses.sum().backward()
    assert active.grad is not None
    assert torch.isfinite(active.grad).all()
    assert active.grad[0, 0, 0, :2].sum() < 0
    assert active.grad[0, 0, 0, 2:].sum() > 0


def test_fragment_relation_loss_runs_with_injective_candidate_slot_matching():
    torch.manual_seed(7)
    module = FragmentRelationEncoder(
        hidden_dim=8,
        atom_dim=len(FORMULA_ATOM_TYPES),
        bond_dim=5,
        slots=4,
        local_nodes=4,
        relation_neighbors=2,
        mapping_topk=2,
        max_local_edges=4,
    )
    parent_atoms = torch.zeros(1, 3, len(FORMULA_ATOM_TYPES))
    parent_atoms[:, :, FORMULA_ATOM_TYPES.index("C")] = 1
    node_mask = torch.ones(1, 3, dtype=torch.bool)
    peaks = torch.randn(1, 1, 8)
    fragment = module(peaks, parent_atoms, node_mask)
    mapped = module.map_to_parent(
        fragment, torch.randn(1, 3, 8), parent_atoms, node_mask,
        project_edges=False,
    )
    edges = torch.zeros(1, 3, 3, 5)
    edges[..., 0] = 1
    edges[:, 0, 1] = edges[:, 1, 0] = torch.tensor([0.0, 1.0, 0.0, 0.0, 0.0])
    batch = {
        "X": parent_atoms,
        "A": edges,
        "num_atoms": [3],
        "node_mask": node_mask,
        "candidate_mappings": [[[[[0, 1]], [[1, 2]]]]],
        "fragment_candidates": [[[
            {"formula": "C2", "complete": True},
            {"formula": "C2", "complete": True},
        ]]],
    }
    cfg = {
        "fragment_candidate_slot_matching_enabled": True,
        "fragment_local_active_loss_weight": 0.5,
        "fragment_local_atom_type_loss_weight": 0.0,
        "fragment_formula_loss_weight": 0.25,
        "fragment_boundary_loss_weight": 0.5,
        "fragment_local_bond_loss_weight": 0.5,
        "fragment_mapping_loss_weight": 0.5,
        "fragment_mapping_singleton_loss_enabled": False,
        "fragment_peak_presence_loss_weight": 0.0,
        "fragment_positive_bond_weight": 0.5,
        "fragment_supervision_exclude_precursor": False,
        "candidate_weights": "uniform",
        "fragment_evidence_tier_prior_decay": 0.0,
        "loss_max_mappings_per_candidate": 4,
        "fragment_relation_loss_weight": 0.2,
        "projected_edge_presence_loss_weight": 0.0,
        "projected_edge_type_loss_weight": 0.0,
        "projected_edge_ranking_loss_weight": 0.0,
    }
    legacy_cfg = dict(cfg)
    legacy_cfg["fragment_candidate_slot_matching_enabled"] = False
    legacy_cfg["fragment_local_active_loss_weight"] = 0.0
    legacy_losses = fragment_relation_loss(
        module, mapped, batch, legacy_cfg, compute_local=True, compute_projection=False
    )
    assert torch.isfinite(legacy_losses["total"])
    torch.testing.assert_close(
        legacy_losses["component_local_active"], torch.tensor(0.0)
    )
    losses = fragment_relation_loss(
        module, mapped, batch, cfg, compute_local=True, compute_projection=False
    )
    assert torch.isfinite(losses["total"])
    assert torch.isfinite(losses["component_local_active"])
    losses["total"].backward()
    assert module.local_active_head.weight.grad is not None
    assert torch.isfinite(module.local_active_head.weight.grad).all()
    assert module.slot_seed.grad is not None
