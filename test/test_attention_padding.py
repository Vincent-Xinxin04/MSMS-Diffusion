"""Padded attention rows must not create non-finite backward gradients."""

import torch

from src.models.global_spectrum_encoder import GlobalSpectrumEncoder
from src.models.graph_transformer import GraphTransformerLayer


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
