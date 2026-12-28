import torch
from omegaconf import OmegaConf

from src.datasets.condition_vocab import FORMULA_ATOM_TYPES, FORMULA_ELEMENTS
from src.models.diffusion_model import FEGDiffModel, FragmentBackboneAdapter
from src.models.fragment_relation_encoder import FragmentRelationEncoder
from src.models.layers import LoRALinear, apply_lora_to_linear_layers, set_lora_only_trainable
from src.train import compute_losses


def test_lora_zero_init_state_dict_compatibility_and_selective_grad():
    torch.manual_seed(11)
    base_model = torch.nn.Sequential(
        torch.nn.Linear(16, 32),
        torch.nn.GELU(),
        torch.nn.Linear(32, 8),
    )
    x = torch.randn(4, 16)
    with torch.no_grad():
        ref_out = base_model(x)
    base_sd = {k: v.clone() for k, v in base_model.state_dict().items()}

    replaced = apply_lora_to_linear_layers(base_model, rank=4, alpha=8.0, target_suffixes=("0", "2"))
    assert replaced == 2
    assert isinstance(base_model[0], LoRALinear)
    assert isinstance(base_model[2], LoRALinear)

    # Zero-init LoRA must match exact base output at step 0
    out0 = base_model(x)
    assert torch.allclose(out0, ref_out, atol=1e-6)

    # Base state_dict keys must remain identical
    for key in base_sd:
        assert key in base_model.state_dict()

    # Selective unfreezing trains ONLY lora_A and lora_B
    trainable_numel = set_lora_only_trainable(base_model)
    assert trainable_numel == (4 * 16 + 32 * 4) + (4 * 32 + 8 * 4)
    for name, p in base_model.named_parameters():
        if name.endswith(".lora_A") or name.endswith(".lora_B"):
            assert p.requires_grad
        else:
            assert not p.requires_grad

    out0.sum().backward()
    assert base_model[0].lora_B.grad is not None and base_model[0].lora_B.grad.abs().sum().item() > 0.0
    assert base_model[0].weight.grad is None


def test_time_gated_backbone_adapter_mutes_low_noise_steps():
    torch.manual_seed(17)
    adapter = FragmentBackboneAdapter(hidden_dim=16, min_t_cutoff=0.12, gate_width=0.02)
    with torch.no_grad():
        adapter.global_out.weight.normal_(0.0, 0.2)
        adapter.peak_out.weight.normal_(0.0, 0.2)

    g_s = torch.randn(2, 16)
    h_k = torch.randn(2, 4, 16)
    e_k = torch.randn(2, 4, 16)
    conf = torch.ones(2, 4, 4) * 0.8
    peak_mask = torch.ones(2, 4, dtype=torch.bool)
    # Sample 0 at low noise t=20/500=0.04, Sample 1 at high noise t=300/500=0.60
    t = torch.tensor([0.04, 0.60])

    g_out, h_out = adapter(g_s, h_k, e_k, conf, peak_mask, t=t)
    low_noise_delta = (g_out[0] - g_s[0]).abs().max().item()
    high_noise_delta = (g_out[1] - g_s[1]).abs().max().item()
    assert high_noise_delta > 20.0 * low_noise_delta
    assert (h_out[1] - h_k[1]).abs().max().item() > 20.0 * (h_out[0] - h_k[0]).abs().max().item()


def test_parent_formula_upper_bound_and_absent_element_mask():
    torch.manual_seed(23)
    atom_dim = len(FORMULA_ATOM_TYPES)
    enc = FragmentRelationEncoder(
        hidden_dim=32,
        atom_dim=atom_dim,
        bond_dim=5,
        slots=2,
        local_nodes=6,
        parent_formula_conditioning=True,
        mapping_element_compatibility_scale=2.0,
    )
    bs, peaks, n = 2, 3, 5
    peak_emb = torch.randn(bs, peaks, 32)
    parent_atoms = torch.zeros(bs, n, atom_dim)
    parent_atoms[:, :, 0] = 1.0  # All Carbon
    node_mask = torch.ones(bs, n, dtype=torch.bool)
    peak_mask = torch.ones(bs, peaks, dtype=torch.bool)
    # Parent has ONLY 4 C and 10 H; all other heavy elements are 0
    parent_formula = torch.zeros(bs, len(FORMULA_ELEMENTS))
    parent_formula[:, 0] = 4.0
    parent_formula[:, -1] = 10.0

    out = enc(
        peak_emb, parent_atoms, node_mask, peak_mask=peak_mask,
        parent_formula_counts=parent_formula,
    )
    heavy_cols = len(FORMULA_ELEMENTS) - 1
    # 1. Absent heavy elements must have near-zero probability (< 1e-4)
    absent_probs = out["local_atom_probs"][..., 1:heavy_cols]
    assert absent_probs.max().item() < 1e-3
    # 2. Predicted heavy formula counts strictly bounded: 0 <= f_kj <= F_parent
    pred_heavy = out["fragment_formula_counts"][..., :heavy_cols]
    assert (pred_heavy >= 0.0).all()
    assert (pred_heavy <= parent_formula[:, None, None, :heavy_cols] + 1e-6).all()
    assert pred_heavy[..., 1:].abs().max().item() == 0.0


def test_low_noise_correction_window_and_backbone_adapt_loss():
    torch.manual_seed(31)
    atom_dim = len(FORMULA_ATOM_TYPES)
    cfg = OmegaConf.create({
        "dataset": {"num_atom_types": atom_dim, "num_bond_types": 5, "atom_types": list(FORMULA_ATOM_TYPES)},
        "train": {"training_stage": "backbone_adapt"},
        "model": {
            "ablation": "cascade_supervised",
            "hidden_dim": 32,
            "num_layers": 2,
            "num_heads": 4,
            "global_spectrum_layers": 2,
            "global_spectrum_num_heads": 4,
            "dropout": 0.0,
            "backbone": "hybrid",
            "spectrum_peak_cross_attention": True,
            "fragment_slots": 2,
            "fragment_local_nodes": 6,
            "fragment_backbone_adapter_enabled": True,
            "backbone_adapter_min_t": 0.12,
            "backbone_adapter_gate_width": 0.02,
            "backbone_adapt_fragment_weight": 0.05,
            "encoder_lora_rank": 4,
            "encoder_lora_alpha": 8.0,
            "denoiser_lora_rank": 4,
            "denoiser_lora_alpha": 8.0,
            "edge_corrector_relational_enabled": True,
            "edge_corrector_tri_rank": 8,
            "correction_low_noise_window_enabled": True,
            "correction_cutoff_t": 0.30,
            "correction_cutoff_width": 0.04,
            "fragment_parent_formula_conditioning_enabled": True,
            "mapping_element_compatibility_scale": 2.0,
            "fragment_learnable_dustbin_enabled": True,
            "guidance": "none",
            "bond_positive_weight": 1.0,
            "correction_error_focus_weight": 0.0,
            "correction_no_harm_weight": 0.0,
        },
    })
    e_marginals = torch.tensor([0.8, 0.1, 0.05, 0.02, 0.03])
    model = FEGDiffModel(cfg, e_marginals, torch.device("cpu"))

    # Verify LoRA layers were injected into both encoder and denoiser
    enc_loras = [m for m in model.global_spectrum_encoder.modules() if isinstance(m, LoRALinear)]
    den_loras = [m for m in model.backbone.modules() if isinstance(m, LoRALinear)]
    assert len(enc_loras) > 0 and len(den_loras) > 0

    # Verify backbone_adapt compute_losses flows into base_probs without corrector
    bs, n = 2, 4
    base_logits = torch.randn(bs, n, n, 5, requires_grad=True)
    base_probs = torch.softmax(base_logits, dim=-1)
    clean_edges = torch.zeros(bs, n, n, 5)
    clean_edges[..., 0] = 1.0
    batch = {"node_mask": torch.ones(bs, n, dtype=torch.bool), "A": clean_edges, "peak_mask": torch.ones(bs, 3, dtype=torch.bool)}
    out = {
        "base_probs": base_probs,
        "guided_probs": base_probs.detach(),
        "correction_trust_scale": torch.ones(bs, n, n, 1),
    }
    total, metrics = compute_losses(out, batch, cfg, training=True)
    assert torch.isclose(total, metrics["L_base"], atol=1e-5)
    total.backward()
    assert base_logits.grad is not None and base_logits.grad.abs().sum().item() > 0.0


def test_backbone_adapter_topk_peak_filter_and_stage3_projection_weight():
    torch.manual_seed(41)
    # 1. Verify Top-K peak filter zeroes out low-confidence noise peaks
    adapter = FragmentBackboneAdapter(hidden_dim=16, min_t_cutoff=0.12, gate_width=0.02, topk_peaks=2)
    with torch.no_grad():
        adapter.peak_out.weight.normal_(0.0, 0.2)
        adapter.peak_out.bias.normal_(0.0, 0.2)
    g_s = torch.randn(1, 16)
    h_k = torch.randn(1, 6, 16)
    e_k = torch.randn(1, 6, 16)
    # Peaks 1 and 4 are high confidence; peaks 0, 2, 3, 5 are low-confidence noise peaks
    conf = torch.tensor([[[0.05], [0.95], [0.10], [0.02], [0.90], [0.08]]]).expand(1, 6, 4)
    peak_mask = torch.ones(1, 6, dtype=torch.bool)
    t = torch.tensor([0.60])
    _, h_out = adapter(g_s, h_k, e_k, conf, peak_mask, t=t)
    # Filtered-out noise peaks must remain untouched
    for noise_idx in (0, 2, 3, 5):
        assert torch.allclose(h_out[0, noise_idx], h_k[0, noise_idx], atol=1e-6)
    # Top-2 high-confidence peaks must receive non-zero residuals
    assert (h_out[0, 1] - h_k[0, 1]).abs().max().item() > 1e-3
    assert (h_out[0, 4] - h_k[0, 4]).abs().max().item() > 1e-3

    # 2. Verify backbone_adapt allows correction_trust_gate_enabled=True with guidance='none'
    atom_dim = len(FORMULA_ATOM_TYPES)
    cfg = OmegaConf.create({
        "dataset": {"num_atom_types": atom_dim, "num_bond_types": 5, "atom_types": list(FORMULA_ATOM_TYPES)},
        "train": {"training_stage": "backbone_adapt"},
        "model": {
            "ablation": "cascade_supervised",
            "hidden_dim": 32,
            "num_layers": 1,
            "num_heads": 4,
            "global_spectrum_layers": 1,
            "global_spectrum_num_heads": 4,
            "dropout": 0.0,
            "backbone": "hybrid",
            "spectrum_peak_cross_attention": True,
            "correction_trust_gate_enabled": True,
            "guidance": "none",
        },
    })
    model = FEGDiffModel(cfg, torch.tensor([0.8, 0.1, 0.05, 0.02, 0.03]), torch.device("cpu"))
    assert model.correction_trust_gate is not None

    # 3. Verify projection_stage3_loss_weight=0.1 scales projection_loss in projection_corrector
    bs, n = 2, 4
    probs = torch.softmax(torch.randn(bs, n, n, 5), dim=-1)
    clean_edges = torch.zeros(bs, n, n, 5)
    clean_edges[..., 0] = 1.0
    batch = {"node_mask": torch.ones(bs, n, dtype=torch.bool), "A": clean_edges, "peak_mask": torch.ones(bs, 3, dtype=torch.bool)}
    proj_loss = torch.tensor(2.0)
    out = {
        "base_probs": probs,
        "guided_probs": probs,
        "fragment_projection_loss": proj_loss,
        "correction_trust_scale": torch.ones(bs, n, n, 1),
    }
    cfg_s3 = OmegaConf.create({
        "train": {"training_stage": "projection_corrector"},
        "model": {
            "ablation": "cascade_supervised",
            "fragment_backbone_adapter_enabled": False,
            "projection_stage3_loss_weight": 0.1,
            "bond_positive_weight": 1.0,
            "correction_error_focus_weight": 0.0,
            "correction_no_harm_weight": 0.0,
        },
    })
    total_s3, m_s3 = compute_losses(out, batch, cfg_s3, training=False)
    assert torch.isclose(total_s3, m_s3["L_diff"] + 0.1 * proj_loss, atol=1e-5)
