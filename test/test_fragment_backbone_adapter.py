import torch

from src.models.diffusion_model import FragmentBackboneAdapter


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
