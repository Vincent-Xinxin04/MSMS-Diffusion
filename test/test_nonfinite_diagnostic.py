"""A failed batch is diagnosed per loss branch without a DDP reducer."""

from types import SimpleNamespace

import torch
from torch import nn

from src.train import diagnose_nonfinite_backward


class _ToyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.value = nn.Parameter(torch.tensor(0.0))

    def forward(self, **_kwargs):
        probabilities = torch.full((1, 2, 2, 5), 0.2) + self.value * 0.0
        return {
            "guided_probs": probabilities,
            "fragment_relation_loss": torch.sqrt(self.value.square()),
            "parameter_anchor": self.value * 0.0,
        }


def test_diagnostic_identifies_fragment_backward_without_updating_model(capsys):
    model = _ToyModel()
    batch = {
        "X": torch.zeros(1, 2, 1),
        "A": torch.nn.functional.one_hot(torch.zeros(1, 2, 2, dtype=torch.long), 5).float(),
        "S": torch.zeros(1, 1, 2),
        "peak_mask": torch.ones(1, 1, dtype=torch.bool),
        "node_mask": torch.ones(1, 2, dtype=torch.bool),
    }
    cfg = SimpleNamespace(model={"ablation": "no_fragment_correction"})
    diagnose_nonfinite_backward(model, batch, batch["A"], torch.ones(1), cfg, rank=0)
    output = capsys.readouterr().out
    assert "FP32 本卡 diffusion 反传" in output
    assert "FP32 fragment 异常运算" in output
    assert model.value.grad is None
