"""Stage 2 & Stage 3 module tests: FragmentBackboneAdapter, GlobalTopologyHead, RelationalEdgeCorrector."""
import torch
from omegaconf import OmegaConf

from src.models.diffusion_model import (
    FragmentBackboneAdapter,
    GlobalTopologyHead,
    RelationalEdgeCorrectorBlock,
)
from src.train import compute_losses, global_topology_targets, pair_mask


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

    out0 = block(edge_hidden, base_probs, pos_sup, neg_sup, headroom, node_mask)
    assert out0.shape == (bs, n, n, de)
    assert torch.allclose(out0, torch.zeros_like(out0), atol=1e-7)

    with torch.no_grad():
        block.out_head.weight.normal_(0.0, 0.1)
        block.out_head.bias.normal_(0.0, 0.05)

    out1 = block(edge_hidden, base_probs, pos_sup, neg_sup, headroom, node_mask)
    assert torch.allclose(out1, out1.transpose(1, 2), atol=1e-6)
    assert torch.allclose(out1[0, 5, :, :], torch.zeros(n, de), atol=1e-7)
    assert torch.allclose(out1[0, :, 5, :], torch.zeros(n, de), atol=1e-7)

    loss = out1.square().sum()
    loss.backward()
    assert edge_hidden.grad is not None and edge_hidden.grad.abs().sum().item() > 0.0

    eh_perturbed = edge_hidden.detach().clone()
    eh_perturbed[0, 0, 2] += 3.0
    eh_perturbed[0, 2, 0] += 3.0
    out2 = block(eh_perturbed, base_probs, pos_sup, neg_sup, headroom, node_mask)
    diff_01 = (out2[0, 0, 1] - out1[0, 0, 1]).abs().max().item()
    assert diff_01 > 1e-4, f"Expected cross-edge coupling on (0,1), got diff={diff_01}"


def test_fragment_backbone_adapter_zero_init_mask_and_grad():
    torch.manual_seed(13)
    bs, peaks, hidden, slots = 2, 5, 32, 4
    adapter = FragmentBackboneAdapter(hidden_dim=hidden)

    g_s = torch.randn(bs, hidden)
    h_k = torch.randn(bs, peaks, hidden)
    e_k = torch.randn(bs, peaks, hidden)
    conf = torch.rand(bs, peaks, slots)
    peak_mask = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 0, 0, 0]], dtype=torch.bool)

    g_out0, h_out0 = adapter(g_s, h_k, e_k, conf, peak_mask)
    assert torch.allclose(g_out0, g_s, atol=1e-7)
    assert torch.allclose(h_out0, h_k, atol=1e-7)

    loss = (g_out0 * torch.randn_like(g_out0)).sum() + (h_out0 * torch.randn_like(h_out0)).sum()
    loss.backward()
    assert adapter.global_out.weight.grad is not None and adapter.global_out.weight.grad.abs().sum().item() > 0.0
    assert adapter.peak_out.weight.grad is not None and adapter.peak_out.weight.grad.abs().sum().item() > 0.0

    with torch.no_grad():
        adapter.peak_out.weight.normal_(0.0, 0.1)
        adapter.peak_out.bias.normal_(0.0, 0.1)
    _, h_out1 = adapter(g_s, h_k, e_k, conf, peak_mask)
    assert torch.allclose(h_out1[0, 3:], h_k[0, 3:], atol=1e-7)
    assert torch.allclose(h_out1[1, 2:], h_k[1, 2:], atol=1e-7)


def test_backbone_adapter_base_loss_weight_in_compute_losses():
    torch.manual_seed(7)
    bs, n, bond_dim = 2, 4, 5
    node_mask = torch.ones(bs, n, dtype=torch.bool)
    clean_edges = torch.zeros(bs, n, n, bond_dim)
    clean_edges[..., 0] = 1.0
    clean_edges[:, 0, 1, :] = torch.tensor([0.0, 1.0, 0.0, 0.0, 0.0])
    clean_edges[:, 1, 0, :] = torch.tensor([0.0, 1.0, 0.0, 0.0, 0.0])

    base_logits = torch.randn(bs, n, n, bond_dim, requires_grad=True)
    base_probs = torch.softmax(base_logits, dim=-1)
    guided_probs = torch.softmax(torch.randn(bs, n, n, bond_dim, requires_grad=True), dim=-1)
    out = {
        "base_probs": base_probs,
        "guided_probs": guided_probs,
        "correction_trust_scale": torch.ones(bs, n, n, 1),
    }
    batch = {"node_mask": node_mask, "A": clean_edges, "peak_mask": torch.ones(bs, 3, dtype=torch.bool)}

    cfg_on = OmegaConf.create({
        "train": {"training_stage": "projection_corrector"},
        "model": {
            "ablation": "cascade_supervised",
            "fragment_backbone_adapter_enabled": True,
            "backbone_adapter_base_loss_weight": 1.0,
            "bond_positive_weight": 1.0,
            "correction_error_focus_weight": 0.0,
            "correction_no_harm_weight": 0.0,
        },
    })
    total_on, metrics_on = compute_losses(out, batch, cfg_on, training=True)
    assert torch.isclose(total_on, metrics_on["L_diff"] + metrics_on["L_base"], atol=1e-5)
    total_on.backward()
    assert base_logits.grad is not None and base_logits.grad.abs().sum().item() > 0.0

    cfg_off = OmegaConf.create({
        "train": {"training_stage": "projection_corrector"},
        "model": {
            "ablation": "cascade_supervised",
            "fragment_backbone_adapter_enabled": False,
            "backbone_adapter_base_loss_weight": 1.0,
            "bond_positive_weight": 1.0,
            "correction_error_focus_weight": 0.0,
            "correction_no_harm_weight": 0.0,
        },
    })
    total_off, metrics_off = compute_losses(
        {
            "base_probs": base_probs.detach(),
            "guided_probs": guided_probs.detach(),
            "correction_trust_scale": torch.ones(bs, n, n, 1),
        },
        batch, cfg_off, training=False,
    )
    assert torch.isclose(total_off, metrics_off["L_diff"], atol=1e-5)


def test_global_topology_head_zero_init_identity_and_grad():
    head = GlobalTopologyHead(hidden_dim=64)
    g = torch.randn(4, 64, requires_grad=True)
    g_out, z_topo = head(g)
    assert z_topo.shape == (4, 8)
    assert torch.allclose(g_out, g, atol=1e-7)
    (g_out.sum() + z_topo.sum()).backward()
    assert head.topo_inject.weight.grad is not None
    assert head.predictor[0].weight.grad is not None


def test_fragment_adapter_peak_summary_zero_init_and_grad():
    adapter = FragmentBackboneAdapter(
        hidden_dim=32, min_t_cutoff=0.12, gate_width=0.02, topk_peaks=4, peak_summary_enabled=True
    )
    B, K, J, L = 2, 8, 2, 6
    g = torch.randn(B, 32)
    h = torch.randn(B, K, 32)
    ev = torch.randn(B, K, 32)
    conf = torch.rand(B, K, J)
    pm = torch.ones(B, K, dtype=torch.bool)
    local = {
        "confidence": conf,
        "peak_presence_prob": torch.rand(B, K),
        "choice": torch.log_softmax(torch.randn(B, K, J), dim=-1),
        "local_active": torch.rand(B, K, J, L),
        "local_edge_prob": torch.softmax(torch.randn(B, K, J, L, L, 5), dim=-1),
    }
    summary = FragmentBackboneAdapter.build_peak_summary(local)
    assert summary.shape == (B, K, 6)
    g_out, h_out = adapter(
        g, h, ev, conf, pm, t=torch.tensor([0.5, 0.5]),
        peak_presence_prob=local["peak_presence_prob"],
        peak_summary=summary,
    )
    assert torch.allclose(g_out, g, atol=1e-7)
    assert torch.allclose(h_out, h, atol=1e-7)
    (g_out.sum() + h_out.sum()).backward()
    assert adapter.peak_summary_proj.weight.grad is not None


def test_global_topology_targets_exact_naphthalene_and_pyridine():
    atom_types = ["C", "N", "O"]
    X = torch.zeros(2, 10, 3)
    node_mask = torch.zeros(2, 10, dtype=torch.bool)
    A = torch.zeros(2, 10, 10, 5)
    A[..., 0] = 1.0

    node_mask[0, :6] = True
    X[0, :5, 0] = 1.0
    X[0, 5, 1] = 1.0
    for i in range(6):
        j = (i + 1) % 6
        A[0, i, j] = A[0, j, i] = 0.0
        A[0, i, j, 4] = A[0, j, i, 4] = 1.0

    node_mask[1, :10] = True
    X[1, :10, 0] = 1.0
    nap_edges = [(0,1),(1,2),(2,3),(3,4),(4,5),(5,0),(5,6),(6,7),(7,8),(8,9),(9,4)]
    for i, j in nap_edges:
        A[1, i, j] = A[1, j, i] = 0.0
        A[1, i, j, 4] = A[1, j, i, 4] = 1.0

    pm = pair_mask(node_mask)
    t = global_topology_targets(X, A, node_mask, pm, atom_types)
    assert t.shape == (2, 8)
    assert abs(t[0, 0].item() - 0.25) < 1e-5
    assert abs(t[0, 1].item() - 0.50) < 1e-5
    assert abs(t[0, 2].item() - 1.00) < 1e-5
    assert t[0, 3].item() == 0.0
    assert abs(t[0, 5].item() - (1.0 / 6.0)) < 1e-5
    assert abs(t[1, 0].item() - 0.50) < 1e-5
    assert abs(t[1, 1].item() - (11.0 / 12.0)) < 1e-5
    assert t[1, 3].item() == 1.0
    assert t[1, 4].item() == 0.0
    assert t[1, 5].item() == 0.0
