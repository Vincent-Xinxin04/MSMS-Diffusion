import torch

from src.models.fragment_relation_encoder import (
    FORMULA_ATOM_TYPES,
    FragmentRelationEncoder,
)


def test_sparse_full_confidence_and_learnable_dustbin():
    torch.manual_seed(11)
    hidden = 32
    atom_dim = len(FORMULA_ATOM_TYPES)
    enc_fixed = FragmentRelationEncoder(
        hidden_dim=hidden,
        atom_dim=atom_dim,
        bond_dim=5,
        slots=2,
        local_nodes=6,
        mapping_assignment="partial_sinkhorn",
        learnable_dustbin=False,
    )
    enc_learn = FragmentRelationEncoder(
        hidden_dim=hidden,
        atom_dim=atom_dim,
        bond_dim=5,
        slots=2,
        local_nodes=6,
        mapping_assignment="partial_sinkhorn",
        learnable_dustbin=True,
    )
    enc_learn.load_state_dict(enc_fixed.state_dict(), strict=False)

    bs, peaks, n = 2, 5, 8
    h_k = torch.randn(bs, peaks, hidden)
    X = torch.nn.functional.one_hot(torch.randint(0, atom_dim, (bs, n)), num_classes=atom_dim).float()
    node_mask = torch.ones(bs, n, dtype=torch.bool)
    peak_mask = torch.ones(bs, peaks, dtype=torch.bool)
    parent_nodes = torch.randn(bs, n, hidden)

    # 1. Sparse forward produces full_confidence covering all 5 peaks while compacting local heads to 2 peaks
    sparse_out = enc_learn(h_k, X, node_mask, peak_mask=peak_mask, local_peak_indices=[[0], [2]])
    assert sparse_out["confidence"].shape == (2, 1, 2)
    assert sparse_out["full_confidence"].shape == (bs, peaks, 2)
    # Gradient from unannotated peak (batch 0, peak 3) reaches confidence_head
    loss_unann = sparse_out["full_confidence"][0, 3].sum()
    loss_unann.backward()
    assert enc_learn.confidence_head.weight.grad is not None
    assert enc_learn.confidence_head.weight.grad.abs().sum().item() > 0.0
    enc_learn.zero_grad()

    # 2. Zero-initialized learnable dustbin matches fixed dustbin=0.0 exactly
    f_fixed = enc_fixed(h_k, X, node_mask, peak_mask=peak_mask)
    f_learn = enc_learn(h_k, X, node_mask, peak_mask=peak_mask)
    m_fixed = enc_fixed.map_to_parent(f_fixed, parent_nodes, X, node_mask, project_edges=True)
    m_learn = enc_learn.map_to_parent(f_learn, parent_nodes, X, node_mask, project_edges=True)
    assert m_learn["mapping_assignment_logits"] is not None
    assert torch.allclose(
        m_fixed["mapping_assignment_logits"],
        m_learn["mapping_assignment_logits"],
        atol=1e-6,
    )

    # 3. Gradient flows into dustbin_head under real cross-entropy targeting the dustbin class
    logits = m_learn["mapping_assignment_logits"]
    target = torch.full(logits.shape[:-1], logits.shape[-1] - 1, dtype=torch.long)
    dustbin_loss = torch.nn.functional.cross_entropy(
        logits.reshape(-1, logits.shape[-1]), target.reshape(-1)
    )
    dustbin_loss.backward()
    assert enc_learn.dustbin_head.weight.grad is not None
    assert enc_learn.dustbin_head.weight.grad.abs().sum().item() > 0.0
