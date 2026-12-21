import torch
from src.models.diffusion_model import FragmentBackboneAdapter, GlobalTopologyHead
from src.train import global_topology_targets, pair_mask


def test_global_topology_head_zero_init_identity_and_grad():
    head = GlobalTopologyHead(hidden_dim=64)
    g = torch.randn(4, 64, requires_grad=True)
    g_out, z_topo = head(g)
    assert z_topo.shape == (4, 8)
    assert torch.allclose(g_out, g, atol=1e-7), "Zero-init topo_inject must preserve g_S exactly at step 0"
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
    # Molecule 0: Pyridine (6 atoms: 5 C + 1 N, 6 aromatic bonds -> 1 ring, hetero_arom_frac = 1/6)
    # Molecule 1: Naphthalene (10 C, 11 aromatic bonds -> 2 rings, multi_ring_flag = 1.0, poly_ring = 0.0)
    atom_types = ["C", "N", "O"]
    X = torch.zeros(2, 10, 3)
    node_mask = torch.zeros(2, 10, dtype=torch.bool)
    A = torch.zeros(2, 10, 10, 5)
    A[..., 0] = 1.0

    # Pyridine
    node_mask[0, :6] = True
    X[0, :5, 0] = 1.0  # 5 C
    X[0, 5, 1] = 1.0   # 1 N
    for i in range(6):
        j = (i + 1) % 6
        A[0, i, j] = A[0, j, i] = 0.0
        A[0, i, j, 4] = A[0, j, i, 4] = 1.0

    # Naphthalene (0-1-2-3-4-5-0 and 4-5-6-7-8-9-4 -> 11 bonds)
    node_mask[1, :10] = True
    X[1, :10, 0] = 1.0
    nap_edges = [(0,1),(1,2),(2,3),(3,4),(4,5),(5,0),(5,6),(6,7),(7,8),(8,9),(9,4)]
    for i, j in nap_edges:
        A[1, i, j] = A[1, j, i] = 0.0
        A[1, i, j, 4] = A[1, j, i, 4] = 1.0

    pm = pair_mask(node_mask)
    t = global_topology_targets(X, A, node_mask, pm, atom_types)
    assert t.shape == (2, 8)
    # Pyridine: 1 ring (0.25), 6 arom bonds (0.5), arom_frac=1.0, multi_ring=0, poly=0, hetero_arom=1/6
    assert abs(t[0, 0].item() - 0.25) < 1e-5
    assert abs(t[0, 1].item() - 0.50) < 1e-5
    assert abs(t[0, 2].item() - 1.00) < 1e-5
    assert t[0, 3].item() == 0.0
    assert abs(t[0, 5].item() - (1.0 / 6.0)) < 1e-5
    # Naphthalene: 2 rings (0.50), 11 arom bonds (11/12), multi_ring=1.0, poly=0.0, hetero_arom=0.0
    assert abs(t[1, 0].item() - 0.50) < 1e-5
    assert abs(t[1, 1].item() - (11.0 / 12.0)) < 1e-5
    assert t[1, 3].item() == 1.0
    assert t[1, 4].item() == 0.0
    assert t[1, 5].item() == 0.0
