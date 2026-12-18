import torch

from src.models.diffusion_model import RelationalEdgeCorrectorBlock


def test_relational_corrector_zero_init_symmetry_and_cross_edge_coupling():
    torch.manual_seed(7)
    bs, n, hidden, de = 2, 6, 32, 5
    block = RelationalEdgeCorrectorBlock(hidden_dim=hidden, bond_dim=de, tri_rank=8)

    edge_hidden = torch.randn(bs, n, n, hidden, requires_grad=True)
    base_probs = torch.softmax(torch.randn(bs, n, n, de), dim=-1)
    pos_sup = torch.rand(bs, n, n, 1) * 2.0
    neg_sup = torch.rand(bs, n, n, 1) * 0.5
    headroom = torch.randn(bs, n) * 0.5
    node_mask = torch.tensor([[1, 1, 1, 1, 1, 0], [1, 1, 1, 1, 0, 0]], dtype=torch.bool)

    # 1. Zero-init output must preserve exact Base36 equivalence at step 0
    out0 = block(edge_hidden, base_probs, pos_sup, neg_sup, headroom, node_mask)
    assert out0.shape == (bs, n, n, de)
    assert torch.allclose(out0, torch.zeros_like(out0), atol=1e-7)

    # 2. After non-zero output weights, output is symmetric, masked, differentiable,
    #    and changing an adjacent edge (0, 2) changes edge (0, 1) (true cross-edge coupling)
    with torch.no_grad():
        block.out_head.weight.normal_(0.0, 0.1)
        block.out_head.bias.normal_(0.0, 0.05)

    out1 = block(edge_hidden, base_probs, pos_sup, neg_sup, headroom, node_mask)
    assert torch.allclose(out1, out1.transpose(1, 2), atol=1e-6)
    # Padded node 5 in batch 0 must be strictly zero
    assert torch.allclose(out1[0, 5, :, :], torch.zeros(n, de), atol=1e-7)
    assert torch.allclose(out1[0, :, 5, :], torch.zeros(n, de), atol=1e-7)

    loss = out1.square().sum()
    loss.backward()
    assert edge_hidden.grad is not None and edge_hidden.grad.abs().sum().item() > 0.0

    # Cross-edge coupling check: perturb edge (0, 2) only, verify edge (0, 1) changes
    eh_perturbed = edge_hidden.detach().clone()
    eh_perturbed[0, 0, 2] += 3.0
    eh_perturbed[0, 2, 0] += 3.0
    out2 = block(eh_perturbed, base_probs, pos_sup, neg_sup, headroom, node_mask)
    diff_01 = (out2[0, 0, 1] - out1[0, 0, 1]).abs().max().item()
    assert diff_01 > 1e-4, f"Expected cross-edge coupling on (0,1), got diff={diff_01}"
