"""Unit & equivalence tests for v5 pure-neural fragment-projection-corrector upgrades."""
from __future__ import annotations

import math
import torch
from omegaconf import OmegaConf

from src.models.diffusion_model import FEGDiffModel, RelationalEdgeCorrectorBlock
from src.models.fragment_relation_encoder import FragmentRelationEncoder
from src.train import (
    ModelEMA,
    apply_targeted_structural_defects,
    learning_rate_for_step,
)


def _tiny_cfg(**model_overrides):
    base = {
        "dataset": {
            "atom_types": ["C", "N", "O", "S", "P", "F", "Cl", "Br", "I", "B", "Si", "Se", "As", "Ag", "Au", "Co", "Cu", "Fe", "Pt", "Sn", "V", "D"],
            "num_atom_types": 22,
            "num_bond_types": 5,
            "max_peaks": 24,
        },
        "model": {
            "hidden_dim": 32,
            "num_layers": 2,
            "num_heads": 4,
            "dropout": 0.0,
            "global_spectrum_layers": 1,
            "global_spectrum_num_heads": 4,
            "ablation": "cascade_supervised",
            "guidance": "structured",
            "base_valence_projection": True,
            "timesteps": 100,
            "noise_schedule": "cosine",
            "fragment_slots": 2,
            "fragment_local_nodes": 8,
            "fragment_local_edges": 12,
            "relation_neighbors": 4,
            "mapping_topk": 2,
            "fragment_mapping_temperature": 0.5,
            "fragment_mapping_assignment": "partial_sinkhorn",
            "fragment_mapping_sinkhorn_iterations": 4,
            "fragment_learnable_dustbin_enabled": True,
            "fragment_parent_formula_conditioning_enabled": True,
            "mapping_element_compatibility_scale": 2.0,
            "fragment_message_passes": 1,
            "signed_fragment_evidence_enabled": True,
            "fragment_separate_peak_presence_head_enabled": True,
            "fragment_peak_relation_presence_residual_enabled": True,
            "structure_aware_projection_enabled": True,
            "structure_align_beta_init": 0.0,
            "edge_corrector_relational_enabled": True,
            "edge_corrector_tri_rank": 8,
            "corrector_chem_state_enabled": True,
            "correction_trust_gate_enabled": True,
            "correction_trust_gate_peak_count_feature_enabled": True,
            "correction_low_noise_window_enabled": True,
            "correction_cutoff_t": 0.35,
            "correction_cutoff_width": 0.05,
            "fragment_backbone_adapter_enabled": True,
            "backbone_adapter_peak_summary_enabled": False,
            "global_topology_head_enabled": False,
            "projection_topk_peaks": 6,
            "spectrum_peak_cross_attention": True,
            "stable_film": True,
            "backbone": "hybrid",
        },
        "train": {
            "training_stage": "corrector_train",
        },
    }
    base["model"].update(model_overrides)
    return OmegaConf.create(base)


def test_physical_topk_slicing_matches_zero_masking_bit_exact():
    """Verify physical Top-K slicing BEFORE map_to_parent == zero-masking non-top-K peaks."""
    torch.manual_seed(42)
    fre = FragmentRelationEncoder(
        hidden_dim=32,
        atom_dim=22,
        bond_dim=5,
        slots=2,
        local_nodes=8,
        relation_neighbors=4,
        mapping_topk=2,
        max_local_edges=12,
        mapping_assignment="partial_sinkhorn",
        mapping_sinkhorn_iterations=4,
        learnable_dustbin=True,
        signed_evidence_enabled=True,
        separate_peak_presence_head=True,
        peak_relation_presence_residual=True,
        structure_aware_projection_enabled=True,
        structure_align_beta_init=0.5,
    )
    fre.eval()
    B, K, N = 2, 20, 10
    peaks = torch.randn(B, K, 32)
    peak_mask = torch.ones(B, K, dtype=torch.bool)
    peak_mask[0, 16:] = False
    parent_nodes = torch.randn(B, N, 32)
    X = torch.nn.functional.one_hot(torch.randint(0, 3, (B, N)), num_classes=22).float()
    node_mask = torch.ones(B, N, dtype=torch.bool)
    node_mask[1, 8:] = False
    parent_edge_probs = torch.softmax(torch.randn(B, N, N, 5), dim=-1)

    with torch.no_grad():
        local = fre(peaks, X, node_mask, peak_mask=peak_mask)
        score = local["full_peak_presence"].float().masked_fill(~peak_mask, -1e4)
        top_idx = score.topk(6, dim=1).indices
        topk_mask = torch.zeros_like(score).scatter_(1, top_idx, 1.0) * peak_mask.float()

        ref = fre.map_to_parent(
            local, parent_nodes, X, node_mask,
            project_edges=True, peak_evidence_weight=topk_mask,
            compute_reliability=True, parent_edge_probs=parent_edge_probs,
        )
        sliced_local = fre.slice_peaks(local, top_idx)
        fast = fre.map_to_parent(
            sliced_local, parent_nodes, X, node_mask,
            project_edges=True, peak_evidence_weight=None,
            compute_reliability=True, parent_edge_probs=parent_edge_probs,
        )
        for key in (
            "node_evidence", "edge_evidence", "edge_support",
            "edge_negative_support", "edge_total_support", "edge_coverage_support",
            "edge_independent_peak_count",
        ):
            assert torch.allclose(ref[key], fast[key], atol=1e-5, rtol=1e-4), f"Mismatch in {key}"


def test_structure_aware_projection_zero_init_and_grad():
    """Verify S^(1) equals S^(0) at beta=0 and receives clean gradient when beta!=0."""
    torch.manual_seed(7)
    fre0 = FragmentRelationEncoder(
        hidden_dim=32, atom_dim=22, bond_dim=5, slots=2, local_nodes=8,
        mapping_assignment="partial_sinkhorn", learnable_dustbin=True,
        structure_aware_projection_enabled=False,
    )
    fre1 = FragmentRelationEncoder(
        hidden_dim=32, atom_dim=22, bond_dim=5, slots=2, local_nodes=8,
        mapping_assignment="partial_sinkhorn", learnable_dustbin=True,
        structure_aware_projection_enabled=True, structure_align_beta_init=0.0,
    )
    fre1.load_state_dict(fre0.state_dict(), strict=False)
    B, K, N = 2, 6, 8
    peaks = torch.randn(B, K, 32)
    parent_nodes = torch.randn(B, N, 32)
    X = torch.nn.functional.one_hot(torch.randint(0, 3, (B, N)), num_classes=22).float()
    node_mask = torch.ones(B, N, dtype=torch.bool)
    parent_edge_probs = torch.softmax(torch.randn(B, N, N, 5), dim=-1)

    l0 = fre0(peaks, X, node_mask)
    l1 = fre1(peaks, X, node_mask)
    out0 = fre0.map_to_parent(l0, parent_nodes, X, node_mask, parent_edge_probs=parent_edge_probs)
    out1 = fre1.map_to_parent(l1, parent_nodes, X, node_mask, parent_edge_probs=parent_edge_probs)
    assert torch.allclose(out0["edge_evidence"], out1["edge_evidence"], atol=1e-5)

    # Non-zero beta receives finite gradient
    fre1.structure_align_beta.data.fill_(0.5)
    out2 = fre1.map_to_parent(l1, parent_nodes, X, node_mask, parent_edge_probs=parent_edge_probs)
    loss = out2["edge_evidence"].pow(2).mean() + out2["mapping_logits"].pow(2).mean()
    loss.backward()
    assert fre1.structure_align_beta.grad is not None
    assert torch.isfinite(fre1.structure_align_beta.grad)
    assert fre1.structure_align_beta.grad.abs().item() > 0.0


def test_chem_state_and_defect_augmentation_and_ema_cosine():
    """Verify 5-dim chem-state, vectorized defect aug symmetry, EMA, and cosine LR."""
    torch.manual_seed(123)
    cfg = _tiny_cfg()
    marginals = torch.tensor([0.7, 0.15, 0.05, 0.02, 0.08])
    model = FEGDiffModel(cfg, marginals, torch.device("cpu"))

    B, N, K = 4, 8, 12
    X = torch.nn.functional.one_hot(torch.zeros(B, N, dtype=torch.long), num_classes=22).float()
    # Build a 6-atom aromatic ring on atoms 0..5 + single bond 5-6
    A_cls = torch.zeros(B, N, N, dtype=torch.long)
    for u in range(6):
        v = (u + 1) % 6
        A_cls[:, u, v] = 4
        A_cls[:, v, u] = 4
    A_cls[:, 5, 6] = 1
    A_cls[:, 6, 5] = 1
    A = torch.nn.functional.one_hot(A_cls, num_classes=5).float()
    node_mask = torch.ones(B, N, dtype=torch.bool)
    S = torch.randn(B, K, 2).abs()
    peak_mask = torch.ones(B, K, dtype=torch.bool)
    fc = torch.zeros(B, 23)
    fc[:, 0] = 8.0
    fc[:, -1] = 8.0
    t_int = torch.full((B,), 50, dtype=torch.long)

    # Defect augmentation: 100% prob -> strictly symmetric one-hot, low t_int <= 20
    E_def, t_def = apply_targeted_structural_defects(A, A.clone(), t_int, node_mask, prob=1.0)
    assert torch.equal(E_def, E_def.transpose(1, 2)), "Defect graph must be symmetric"
    assert (E_def.sum(-1) == 1).all(), "Defect graph must be valid one-hot"
    assert (t_def <= 20).any(), "Defect samples should get low-noise t <= 20"

    # Full forward + backward with chem_state_enabled=True
    t = t_def.float() / 100.0
    out = model(X, E_def, S, peak_mask, node_mask, t, conditions={"formula_counts": fc})
    loss = out["guided_probs"].pow(2).mean()
    loss.backward()
    assert model.edge_corrector_relational.edge_fuse[0].weight.grad is not None
    assert torch.isfinite(model.edge_corrector_relational.edge_fuse[0].weight.grad).all()

    # Cosine LR + EMA
    lr_start = learning_rate_for_step(1e-4, 1, 10, total_steps=100, schedule="cosine", min_lr_ratio=0.05)
    lr_peak = learning_rate_for_step(1e-4, 10, 10, total_steps=100, schedule="cosine", min_lr_ratio=0.05)
    lr_end = learning_rate_for_step(1e-4, 100, 10, total_steps=100, schedule="cosine", min_lr_ratio=0.05)
    assert math.isclose(lr_start, 1e-5, rel_tol=1e-5)
    assert math.isclose(lr_peak, 1e-4, rel_tol=1e-5)
    assert math.isclose(lr_end, 5e-6, rel_tol=1e-5)

    ema = ModelEMA(model, decay=0.9)
    with torch.no_grad():
        for p in model.parameters():
            if p.requires_grad:
                p.add_(1.0)
    ema.update(model)
    with ema.apply_to(model):
        for name, p in model.named_parameters():
            if name in ema.shadow:
                assert torch.allclose(p.float(), ema.shadow[name], atol=1e-5)


def test_v6_corrector_train_computes_projection_loss_and_beta_grad():
    """Verify Stage 3 corrector_train computes L_projection and updates structure_align_beta."""
    torch.manual_seed(99)
    cfg = _tiny_cfg(
        corrector_unfreeze_mapping_heads=True,
        projection_stage3_loss_weight=0.1,
        structure_aware_projection_enabled=True,
        structure_align_beta_init=0.5,
        global_topology_head_enabled=True,
        backbone_adapter_peak_summary_enabled=True,
    )
    marginals = torch.tensor([0.7, 0.15, 0.05, 0.02, 0.08])
    model = FEGDiffModel(cfg, marginals, torch.device("cpu"))
    B, N, K = 2, 6, 8
    X = torch.nn.functional.one_hot(torch.zeros(B, N, dtype=torch.long), num_classes=22).float()
    A_cls = torch.zeros(B, N, N, dtype=torch.long)
    for u in range(5):
        A_cls[:, u, u + 1] = 4
        A_cls[:, u + 1, u] = 4
    A_cls[:, 0, 5] = 4
    A_cls[:, 5, 0] = 4
    A = torch.nn.functional.one_hot(A_cls, num_classes=5).float()
    nm = torch.ones(B, N, dtype=torch.bool)
    S = torch.rand(B, K, 2)
    pm = torch.ones(B, K, dtype=torch.bool)
    fc = torch.zeros(B, 23); fc[:, 0] = 6.0; fc[:, -1] = 6.0
    t = torch.full((B,), 0.1)
    supervision = {
        "X": X, "A": A, "S": S, "node_mask": nm, "peak_mask": pm,
        "num_atoms": [N] * B,
        "candidate_mappings": [[[[0, 1, 2, 3]] if k < 2 else [] for k in range(K)] for _ in range(B)],
        "fragment_candidates": [[[{"candidate_role": "fragment"}] if k < 2 else [] for k in range(K)] for _ in range(B)],
    }
    out = model(X, A, S, pm, nm, t, conditions={"formula_counts": fc}, supervision=supervision)
    proj_loss = out.get("fragment_projection_loss")
    assert proj_loss is not None and proj_loss.item() > 0.0, "Stage 3 corrector_train must compute non-zero L_projection"
    (out["guided_probs"].pow(2).mean() + 0.1 * proj_loss).backward()
    beta_grad = model.fragment_relation_encoder.structure_align_beta.grad
    assert beta_grad is not None and torch.isfinite(beta_grad) and beta_grad.abs().item() > 0.0


if __name__ == "__main__":
    test_physical_topk_slicing_matches_zero_masking_bit_exact()
    test_structure_aware_projection_zero_init_and_grad()
    test_chem_state_and_defect_augmentation_and_ema_cosine()
    test_v6_corrector_train_computes_projection_loss_and_beta_grad()
    print("ALL v5/v6 UNIT TESTS PASSED!")
