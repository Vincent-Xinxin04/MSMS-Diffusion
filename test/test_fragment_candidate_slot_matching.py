import numpy as np
import torch

from src.models.fragment_relation_encoder import (
    _component_term_for_diagnostics,
    FragmentRelationEncoder,
    _batched_candidate_local_losses,
    _candidate_conditioned_relation_pair_loss,
    fragment_relation_loss,
    _injective_candidate_slot_marginal,
    _slot_pair_relation_logits,
)
from src.datasets.condition_vocab import FORMULA_ATOM_TYPES
from src.models.fragment_relation_encoder import parse_fragment_formula
from src.audit_fragment_joint_mapping import (
    _binary_calibration_summary,
    _partial_sinkhorn_assignment_logits,
)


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


def test_component_gradient_diagnostic_preserves_graph_only_when_enabled():
    value = torch.tensor([1.0, 2.0], requires_grad=True)
    detached = _component_term_for_diagnostics(value, False)
    preserved = _component_term_for_diagnostics(value, True)
    assert not detached.requires_grad
    assert preserved.requires_grad
    preserved.sum().backward()
    assert torch.equal(value.grad, torch.ones_like(value))


def test_binary_calibration_summary_reports_perfect_calibration():
    summary = _binary_calibration_summary([0.1, 0.9, 0.2, 0.8], [0, 1, 0, 1])
    assert summary["count"] == 4
    assert summary["precision"] == 1.0
    assert summary["recall"] == 1.0
    assert summary["f1"] == 1.0
    assert summary["brier"] < 0.05
    assert summary["ece"] < 0.2


def test_binary_calibration_summary_handles_single_class_rows():
    summary = _binary_calibration_summary([0.2, 0.3], [0, 0])
    assert summary["count"] == 2
    assert summary["positive_fraction"] == 0.0
    assert np.isfinite(summary["brier"])


def test_partial_sinkhorn_audit_logits_include_column_capacity_and_dustbin():
    scores = np.asarray([[3.0, 0.0], [2.0, 0.0]])
    activity = np.asarray([1.0, 1.0])
    logits = _partial_sinkhorn_assignment_logits(scores, activity, 0.0, 1.0, 8)
    assert logits.shape == (2, 3)
    assert np.isfinite(logits).all()
    # Both rows compete for parent 0, so its column dual reduces both scores.
    assert logits[0, 0] < scores[0, 0]
    assert logits[1, 0] < scores[1, 0]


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


def test_slot_pair_relation_logits_preserve_direction_when_peaks_are_swapped():
    torch.manual_seed(11)
    module = FragmentRelationEncoder(
        hidden_dim=8, atom_dim=len(FORMULA_ATOM_TYPES), bond_dim=5,
        slots=4, local_nodes=4,
    )
    module.eval()
    left = torch.randn(4, 8, requires_grad=True)
    right = torch.randn(4, 8, requires_grad=True)
    forward = _slot_pair_relation_logits(module, left, right)
    reverse = _slot_pair_relation_logits(module, right, left).transpose(0, 1)
    batched = _slot_pair_relation_logits(
        module, torch.stack([left, right]), torch.stack([right, left])
    )
    torch.testing.assert_close(batched[0], forward)
    torch.testing.assert_close(batched[1], _slot_pair_relation_logits(module, right, left))
    torch.testing.assert_close(forward[..., 0], reverse[..., 0])
    torch.testing.assert_close(forward[..., 1], reverse[..., 2])
    torch.testing.assert_close(forward[..., 2], reverse[..., 1])
    torch.testing.assert_close(forward[..., 3], reverse[..., 4])
    torch.testing.assert_close(forward[..., 4], reverse[..., 3])


def test_candidate_conditioned_relation_pair_loss_uses_matched_slot_posteriors():
    torch.manual_seed(13)
    module = FragmentRelationEncoder(
        hidden_dim=8, atom_dim=len(FORMULA_ATOM_TYPES), bond_dim=5,
        slots=4, local_nodes=4,
    )
    module.eval()
    left = torch.randn(4, 8, requires_grad=True)
    right = torch.randn(4, 8, requires_grad=True)
    left_choices = [
        (0, {0, 1}, parse_fragment_formula("C2H2O"), 1.0),
        (1, {0, 2}, parse_fragment_formula("C2"), 1.0),
    ]
    right_choices = [
        (0, {0, 1}, parse_fragment_formula("C2"), 1.0),
        (1, {1, 2}, parse_fragment_formula("C2H2"), 1.0),
    ]
    posterior = {
        0: torch.tensor([1.0, 0.0, 0.0, 0.0]),
        1: torch.tensor([0.0, 1.0, 0.0, 0.0]),
    }
    loss, candidate_pair_count, observation_count = _candidate_conditioned_relation_pair_loss(
        module, left, right, left_choices, right_choices,
        posterior, posterior, same_precursor_state=True,
    )
    assert loss is not None and torch.isfinite(loss)
    assert candidate_pair_count == 4
    assert observation_count == 4
    slot_order = torch.tensor([2, 0, 3, 1])
    reordered, _, _ = _candidate_conditioned_relation_pair_loss(
        module,
        left[slot_order], right[slot_order],
        list(reversed(left_choices)), list(reversed(right_choices)),
        {key: value[slot_order] for key, value in posterior.items()},
        {key: value[slot_order] for key, value in posterior.items()},
        same_precursor_state=True,
    )
    torch.testing.assert_close(loss, reordered)
    loss.backward()
    assert left.grad is not None and torch.isfinite(left.grad).all()
    assert right.grad is not None and torch.isfinite(right.grad).all()
    assert module.relation_head[0].weight.grad is not None


def test_candidate_relation_masks_neutral_loss_without_precursor_context():
    torch.manual_seed(17)
    module = FragmentRelationEncoder(
        hidden_dim=8, atom_dim=len(FORMULA_ATOM_TYPES), bond_dim=5,
        slots=4, local_nodes=4,
    ).eval()
    left = torch.randn(4, 8, requires_grad=True)
    right = torch.randn(4, 8, requires_grad=True)
    choices_left = [(0, {0, 1}, None, 1.0)]
    choices_right = [(0, {0, 2}, None, 1.0)]
    posterior = {0: torch.tensor([1.0, 0.0, 0.0, 0.0])}
    loss, _, _ = _candidate_conditioned_relation_pair_loss(
        module, left, right, choices_left, choices_right,
        posterior, posterior, same_precursor_state=False,
    )
    assert loss is not None
    loss.backward()
    torch.testing.assert_close(
        module.relation_head[-1].weight.grad[2],
        torch.zeros_like(module.relation_head[-1].weight.grad[2]),
    )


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


def test_mapping_unmatched_supervision_trains_parent_and_dustbin_rows():
    batch_size, peaks, slots, local_nodes, parent_nodes = 1, 1, 4, 4, 2
    bond_dim, atom_types = 4, 4
    active = torch.full((batch_size, peaks, slots, local_nodes), 0.5)
    mapping_logits = torch.zeros(batch_size, peaks, slots, local_nodes, parent_nodes)
    assignment_logits = torch.zeros(
        batch_size, peaks, slots, local_nodes, parent_nodes + 1, requires_grad=True
    )
    local_bond_logits = torch.zeros(
        batch_size, peaks, slots, local_nodes, local_nodes, bond_dim
    )
    local_atom_logits = torch.zeros(batch_size, peaks, slots, local_nodes, atom_types)
    prediction = {
        "local_active": active,
        "mapping_logits": mapping_logits,
        "mapping_assignment_logits": assignment_logits,
        "local_bond_logits": local_bond_logits,
        "local_atom_logits": local_atom_logits,
    }
    parent_edges = torch.zeros(parent_nodes, parent_nodes, bond_dim)
    parent_edges[..., 0] = 1
    parent_atom_types = torch.eye(atom_types)[:parent_nodes]
    mapping_scores = np.zeros((batch_size, peaks, slots, local_nodes, parent_nodes))
    mapping_scores[0, 0, :, 0, 0] = 10
    mapping_scores[0, 0, :, 1, 1] = 10
    activity_cpu = active.numpy().copy()
    active_weights = torch.ones(1, slots, local_nodes)

    outputs = _batched_candidate_local_losses(
        prediction, parent_edges, parent_atom_types, 0, [0], 0.5,
        mapping_scores, activity_cpu, active_weights, [[0, 1]],
        0.5, 0.0, False, supervise_unmatched_mappings=True,
    )
    mapping_losses = outputs[3]
    assert torch.all(mapping_losses > 0)
    mapping_losses.mean().backward()
    assert assignment_logits.grad is not None
    # Two mapped rows and two null rows both receive balanced CE gradients.
    grad = assignment_logits.grad[0, 0, 0]
    assert grad[:2, :parent_nodes].abs().sum() > 0
    assert grad[2:, parent_nodes].sum() < 0


def test_matched_assignment_supervision_ignores_rows_outside_annotated_fragment():
    batch_size, peaks, slots, local_nodes, parent_nodes = 1, 1, 4, 4, 2
    bond_dim, atom_types = 4, 4
    active = torch.full((batch_size, peaks, slots, local_nodes), 0.5)
    mapping_logits = torch.zeros(batch_size, peaks, slots, local_nodes, parent_nodes)
    assignment_logits = torch.zeros(
        batch_size, peaks, slots, local_nodes, parent_nodes + 1, requires_grad=True
    )
    local_bond_logits = torch.zeros(
        batch_size, peaks, slots, local_nodes, local_nodes, bond_dim
    )
    local_atom_logits = torch.zeros(batch_size, peaks, slots, local_nodes, atom_types)
    prediction = {
        "local_active": active,
        "mapping_logits": mapping_logits,
        "mapping_assignment_logits": assignment_logits,
        "local_bond_logits": local_bond_logits,
        "local_atom_logits": local_atom_logits,
    }
    parent_edges = torch.zeros(parent_nodes, parent_nodes, bond_dim)
    parent_edges[..., 0] = 1
    parent_atom_types = torch.eye(atom_types)[:parent_nodes]
    mapping_scores = np.zeros((batch_size, peaks, slots, local_nodes, parent_nodes))
    mapping_scores[0, 0, :, 0, 0] = 10
    mapping_scores[0, 0, :, 1, 1] = 10
    activity_cpu = active.numpy().copy()
    active_weights = torch.ones(1, slots, local_nodes)

    outputs = _batched_candidate_local_losses(
        prediction, parent_edges, parent_atom_types, 0, [0], 0.5,
        mapping_scores, activity_cpu, active_weights, [[0, 1]],
        0.5, 0.0, False, supervise_matched_assignment_rows=True,
    )
    outputs[3].mean().backward()
    grad = assignment_logits.grad[0, 0, 0]
    assert grad[:2, :parent_nodes].abs().sum() > 0
    # The other rows are absent from this annotated fragment. Their activity
    # is trained separately, so mapping loss must not call them dustbin cases.
    torch.testing.assert_close(grad[2:], torch.zeros_like(grad[2:]))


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
    peaks = torch.randn(1, 2, 8)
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
        "candidate_mappings": [[
            [[[0, 1]], [[0, 2]]],
            [[[0, 1]], [[1, 2]]],
        ]],
        "fragment_candidates": [[
            [
                {"formula": "C2", "ion_formula": "C2H2O", "complete": True},
                {"formula": "C2", "ion_formula": "C2", "complete": True},
            ],
            [
                {"formula": "C2", "ion_formula": "C2", "complete": True},
                {"formula": "C2", "ion_formula": "C2H2", "complete": True},
            ],
        ]],
        "supervision_metadata": [{
            "precursor_type": "[M+H]+", "ion_mode": "positive"
        }],
    }
    cfg = {
        "fragment_candidate_slot_matching_enabled": True,
        "fragment_candidate_conditioned_relation_loss_enabled": True,
        "fragment_local_active_loss_weight": 0.5,
        "fragment_local_atom_type_loss_weight": 0.0,
        "fragment_formula_loss_weight": 0.25,
        "fragment_boundary_loss_weight": 0.5,
        "fragment_local_bond_loss_weight": 0.5,
        "fragment_mapping_loss_weight": 0.5,
        "fragment_mapping_unmatched_supervision_enabled": True,
        "fragment_mapping_singleton_loss_enabled": False,
        "fragment_peak_presence_loss_weight": 0.0,
        "fragment_positive_bond_weight": 0.5,
        "fragment_supervision_exclude_precursor": False,
        "candidate_weights": "uniform",
        "fragment_evidence_tier_prior_decay": 0.0,
        "loss_max_mappings_per_candidate": 4,
        "fragment_relation_loss_weight": 0.2,
        "fragment_candidate_relation_peak_pair_limit": 64,
        "fragment_candidate_relation_mappings_per_pair": 1,
        "projected_edge_presence_loss_weight": 0.0,
        "projected_edge_type_loss_weight": 0.0,
        "projected_edge_ranking_loss_weight": 0.0,
    }
    legacy_cfg = dict(cfg)
    legacy_cfg["fragment_candidate_slot_matching_enabled"] = False
    legacy_cfg["fragment_candidate_conditioned_relation_loss_enabled"] = False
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
    assert torch.isfinite(losses["mapping"])
    assert torch.isfinite(losses["component_local_active"])
    torch.testing.assert_close(losses["candidate_relation_pairs"], torch.tensor(4.0))
    torch.testing.assert_close(losses["candidate_relation_observations"], torch.tensor(4.0))
    losses["total"].backward()
    assert module.local_active_head.weight.grad is not None
    assert torch.isfinite(module.local_active_head.weight.grad).all()
    assert module.slot_seed.grad is not None
