import torch
from omegaconf import OmegaConf

from src.models.diffusion_model import FragmentBackboneAdapter
from src.train import compute_losses


def test_fragment_backbone_adapter_zero_init_mask_and_grad():
    torch.manual_seed(13)
    bs, peaks, hidden, slots = 2, 5, 32, 4
    adapter = FragmentBackboneAdapter(hidden_dim=hidden)

    g_s = torch.randn(bs, hidden)
    h_k = torch.randn(bs, peaks, hidden)
    e_k = torch.randn(bs, peaks, hidden)
    conf = torch.rand(bs, peaks, slots)
    peak_mask = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 0, 0, 0]], dtype=torch.bool)

    # 1. Zero-init must preserve exact g_S and h_k at step 0
    g_out0, h_out0 = adapter(g_s, h_k, e_k, conf, peak_mask)
    assert torch.allclose(g_out0, g_s, atol=1e-7)
    assert torch.allclose(h_out0, h_k, atol=1e-7)

    # 2. Masked peaks stay unmodified even after non-zero weights, and gradients flow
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
    # Guided probs detached from base_logits to prove L_base alone drives gradient into base_logits.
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

    # Disabled adapter must not add L_base to total even if weight > 0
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
