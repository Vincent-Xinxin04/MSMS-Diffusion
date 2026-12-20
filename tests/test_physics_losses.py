import torch
from src.train import differentiable_physics_losses, pair_mask


def _benzene_clean():
    # 6 carbons in an aromatic ring (bond class 4 = aromatic, bond order 1.5 -> deg=2, bo=3.0 per C)
    atom_types = ["C", "N", "O", "Cl"]
    X = torch.zeros(1, 6, 4)
    X[0, :, 0] = 1.0  # all C
    node_mask = torch.ones(1, 6, dtype=torch.bool)
    pm = pair_mask(node_mask)
    A = torch.zeros(1, 6, 6, 5)
    A[..., 0] = 1.0
    for i in range(6):
        j = (i + 1) % 6
        A[0, i, j] = 0.0
        A[0, j, i] = 0.0
        A[0, i, j, 4] = 1.0
        A[0, j, i, 4] = 1.0
    return X, A, node_mask, pm, atom_types


def test_physics_losses_zero_at_ground_truth():
    X, A, nm, pm, atom_types = _benzene_clean()
    t_norm = torch.tensor([0.0])
    l_val, l_h, l_arom = differentiable_physics_losses(A, A, X, nm, pm, atom_types, t_norm, max_t_norm=0.4)
    assert l_val.item() == 0.0
    assert l_h.item() == 0.0
    assert l_arom.item() == 0.0


def test_physics_losses_penalize_violations_and_backprop():
    X, A, nm, pm, atom_types = _benzene_clean()
    # Create a corrupted prediction:
    # - Make edge (0,1) double, (0,2) triple, (0,3) double -> C0 has bo=7 > 4 (valence violation)
    # - Make edge (4,5) dangling aromatic -> atom 4,5 have arom_deg=1 (aromatic violation)
    # - Total bond order != benzene (9.0) -> H-count violation
    logits = torch.full((1, 6, 6, 5), -5.0, requires_grad=True)
    with torch.no_grad():
        logits[0, :, :, 0] = 5.0  # default no-bond
        for (i, j, cls) in [(0, 1, 2), (0, 2, 3), (0, 3, 2), (4, 5, 4)]:
            logits[0, i, j] = -5.0
            logits[0, j, i] = -5.0
            logits[0, i, j, cls] = 5.0
            logits[0, j, i, cls] = 5.0
    probs = torch.softmax(logits, dim=-1)
    t_norm = torch.tensor([0.1])  # w_t = 0.75
    l_val, l_h, l_arom = differentiable_physics_losses(probs, A, X, nm, pm, atom_types, t_norm, max_t_norm=0.4)
    assert l_val.item() > 0.5
    assert l_h.item() > 0.01
    assert l_arom.item() > 0.2
    (l_val + l_h + l_arom).backward()
    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()
    assert logits.grad.abs().sum().item() > 0.0


def test_physics_losses_muted_at_high_noise():
    X, A, nm, pm, atom_types = _benzene_clean()
    probs = torch.full_like(A, 0.2)
    t_norm = torch.tensor([0.5])  # >= max_t_norm=0.4 -> w_t = 0
    l_val, l_h, l_arom = differentiable_physics_losses(probs, A, X, nm, pm, atom_types, t_norm, max_t_norm=0.4)
    assert l_val.item() == 0.0
    assert l_h.item() == 0.0
    assert l_arom.item() == 0.0
