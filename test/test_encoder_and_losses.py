"""Encoder, attention padding, batchwise contrastive loss, and sparse dustbin tests."""
import numpy as np
import torch
import torch.nn.functional as F

from src.models.fragment_relation_encoder import FORMULA_ATOM_TYPES, FragmentRelationEncoder
from src.models.global_spectrum_encoder import GlobalSpectrumEncoder
from src.models.graph_transformer import GraphTransformerLayer
from src.pretrain_encoder import (
    augment,
    augmented_peak_loss,
    cross_energy_peak_loss,
    matching_peak_indices,
)


def _assert_finite_gradients(module, loss):
    assert torch.isfinite(loss)
    loss.backward()
    for name, parameter in module.named_parameters():
        if parameter.grad is not None:
            assert torch.isfinite(parameter.grad).all(), name


def test_spectrum_attention_with_padded_peaks_has_finite_gradients():
    torch.manual_seed(7)
    encoder = GlobalSpectrumEncoder(hidden_dim=32, num_layers=2, num_heads=4, dropout=0)
    spectra = torch.tensor([
        [[71.0, 1.0], [0.0, 0.0], [0.0, 0.0]],
        [[53.0, 0.8], [91.0, 0.3], [0.0, 0.0]],
    ])
    peak_mask = torch.tensor([[True, False, False], [True, True, False]])
    formula = torch.zeros(2, 120)
    peaks, global_embedding = encoder(spectra, peak_mask, formula)
    _assert_finite_gradients(encoder, peaks.square().sum() + global_embedding.square().sum())


def test_graph_attention_with_padded_atoms_has_finite_gradients():
    torch.manual_seed(11)
    layer = GraphTransformerLayer(32, 4, 0.0, 32, backbone="hybrid")
    node_mask = torch.tensor([[True, True, False, False], [True, False, False, False]])
    nodes = torch.randn(2, 4, 32, requires_grad=True)
    edges = torch.randn(2, 4, 4, 32, requires_grad=True)
    condition = torch.randn(2, 32, requires_grad=True)
    adjacency = torch.zeros(2, 4, 4)
    result_nodes, result_edges = layer(nodes, edges, node_mask, condition, adjacency)
    _assert_finite_gradients(layer, result_nodes.square().sum() + result_edges.square().sum())
    assert torch.isfinite(nodes.grad).all()
    assert torch.isfinite(edges.grad).all()
    assert torch.isfinite(condition.grad).all()


def test_stable_film_bounds_hidden_state_under_large_condition():
    torch.manual_seed(19)
    layer = GraphTransformerLayer(32, 4, 0.0, 32, backbone="hybrid", stable_film=True)
    nodes = torch.randn(1, 4, 32, requires_grad=True)
    edges = torch.randn(1, 4, 4, 32, requires_grad=True)
    condition = (torch.randn(1, 32) * 1e6).requires_grad_()
    node_mask = torch.tensor([[True, True, False, False]])
    result_nodes, result_edges = layer(nodes, edges, node_mask, condition, torch.zeros(1, 4, 4))
    assert result_nodes.abs().max() < 10
    _assert_finite_gradients(layer, result_nodes.square().sum() + result_edges.square().sum())


def test_augmentation_keeps_valid_peaks_and_one_mask_per_eligible_spectrum():
    torch.manual_seed(17)
    original = torch.tensor([
        [True, True, True, True],
        [True, True, False, False],
        [True, False, False, False],
    ])
    batch = {"peaks": torch.ones(3, 4, 2), "peak_mask": original}
    augmented, masked = augment(batch, dropout=0.5, jitter=0.1)
    counts = augmented["peak_mask"].sum(-1)
    assert (counts >= torch.minimum(original.sum(-1), torch.full_like(counts, 2))).all()
    assert torch.equal(masked.sum(-1), (counts >= 3).long())
    assert not (masked & ~augmented["peak_mask"]).any()
    assert torch.equal(batch["peak_mask"], original)


def test_batched_peak_augmentation_matches_rowwise_reference():
    torch.manual_seed(21)
    first = F.normalize(torch.randn(4, 5, 8), dim=-1).detach().requires_grad_()
    second = F.normalize(torch.randn(4, 5, 8), dim=-1).detach().requires_grad_()
    valid = torch.tensor([
        [True, True, True, False, False],
        [True, False, False, False, False],
        [True, True, True, True, True],
        [False, False, False, False, False],
    ])
    expected = []
    for row in range(4):
        indices = torch.where(valid[row])[0]
        if len(indices) < 2:
            continue
        logits = first[row, indices] @ second[row, indices].T / 0.1
        target = torch.arange(len(indices))
        expected.append((F.cross_entropy(logits, target) + F.cross_entropy(logits.T, target)) / 2)
    actual = augmented_peak_loss(first, second, valid, 0.1)
    reference = torch.stack(expected).mean()
    assert torch.allclose(actual, reference, atol=1e-6)
    expected_gradient = torch.autograd.grad(reference, (first, second), retain_graph=True)
    actual_gradient = torch.autograd.grad(actual, (first, second))
    assert all(torch.allclose(a, b, atol=1e-6) for a, b in zip(actual_gradient, expected_gradient))


def test_batched_cross_energy_matches_pairwise_reference():
    torch.manual_seed(31)
    z = F.normalize(torch.randn(4, 4, 8), dim=-1).detach().requires_grad_()
    masses = (
        [100.0, 150.0, 200.0, 0.0],
        [100.0001, 150.0001, 200.0001, 0.0],
        [40.0, 80.0, 0.0, 0.0],
        [40.0001, 80.0001, 0.0, 0.0],
    )
    metadata = []
    for index, values in enumerate(masses):
        mask = np.asarray([value > 0 for value in values])
        metadata.append({
            "peaks": np.stack([values, [1.0] * 4], axis=-1),
            "peak_mask": mask,
            "precursor_type": "[M+H]+",
            "ion_mode": 1,
            "instrument_type": "HCD",
            "instrument": 1,
            "energy_text": "20" if index % 2 == 0 else "30",
        })
    reference = []
    for group in range(2):
        a, b = metadata[2 * group : 2 * group + 2]
        matches = matching_peak_indices(a, b)
        scores = z[2 * group, : int(a["peak_mask"].sum())] @ z[2 * group + 1, : int(b["peak_mask"].sum())].T / 0.1
        left = torch.tensor([i for i, _ in matches])
        right = torch.tensor([j for _, j in matches])
        reference.append((F.cross_entropy(scores[left], right) + F.cross_entropy(scores.T[right], left)) / 2)
    actual, matched = cross_energy_peak_loss(
        z,
        torch.tensor(np.stack([item["peak_mask"] for item in metadata])),
        metadata,
        np.zeros(2, dtype=bool),
        0.1,
    )
    assert matched == 5
    reference_loss = torch.stack(reference).mean()
    assert torch.allclose(actual, reference_loss, atol=1e-6)
    expected_gradient = torch.autograd.grad(reference_loss, z, retain_graph=True)[0]
    actual_gradient = torch.autograd.grad(actual, z)[0]
    assert torch.allclose(actual_gradient, expected_gradient, atol=1e-6)


def test_sparse_full_confidence_and_learnable_dustbin():
    torch.manual_seed(11)
    hidden = 32
    atom_dim = len(FORMULA_ATOM_TYPES)
    enc_fixed = FragmentRelationEncoder(
        hidden_dim=hidden, atom_dim=atom_dim, bond_dim=5, slots=2, local_nodes=6,
        mapping_assignment="partial_sinkhorn", learnable_dustbin=False,
    )
    enc_learn = FragmentRelationEncoder(
        hidden_dim=hidden, atom_dim=atom_dim, bond_dim=5, slots=2, local_nodes=6,
        mapping_assignment="partial_sinkhorn", learnable_dustbin=True,
    )
    enc_learn.load_state_dict(enc_fixed.state_dict(), strict=False)

    bs, peaks, n = 2, 5, 8
    h_k = torch.randn(bs, peaks, hidden)
    X = torch.nn.functional.one_hot(torch.randint(0, atom_dim, (bs, n)), num_classes=atom_dim).float()
    node_mask = torch.ones(bs, n, dtype=torch.bool)
    peak_mask = torch.ones(bs, peaks, dtype=torch.bool)
    parent_nodes = torch.randn(bs, n, hidden)

    sparse_out = enc_learn(h_k, X, node_mask, peak_mask=peak_mask, local_peak_indices=[[0], [2]])
    assert sparse_out["confidence"].shape == (2, 1, 2)
    assert sparse_out["full_confidence"].shape == (bs, peaks, 2)
    loss_unann = sparse_out["full_confidence"][0, 3].sum()
    loss_unann.backward()
    assert enc_learn.confidence_head.weight.grad is not None
    assert enc_learn.confidence_head.weight.grad.abs().sum().item() > 0.0
    enc_learn.zero_grad()

    f_fixed = enc_fixed(h_k, X, node_mask, peak_mask=peak_mask)
    f_learn = enc_learn(h_k, X, node_mask, peak_mask=peak_mask)
    m_fixed = enc_fixed.map_to_parent(f_fixed, parent_nodes, X, node_mask, project_edges=True)
    m_learn = enc_learn.map_to_parent(f_learn, parent_nodes, X, node_mask, project_edges=True)
    assert m_learn["mapping_assignment_logits"] is not None
    assert torch.allclose(m_fixed["mapping_assignment_logits"], m_learn["mapping_assignment_logits"], atol=1e-6)

    logits = m_learn["mapping_assignment_logits"]
    target = torch.full(logits.shape[:-1], logits.shape[-1] - 1, dtype=torch.long)
    dustbin_loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), target.reshape(-1))
    dustbin_loss.backward()
    assert enc_learn.dustbin_head.weight.grad is not None
    assert enc_learn.dustbin_head.weight.grad.abs().sum().item() > 0.0
