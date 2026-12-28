"""Neuraldecipher fingerprint-to-CDDD regression model.

The model predicts a 512-dimensional CDDD representation from a 4096-bit
Morgan fingerprint. A separately pretrained CDDD decoder reconstructs SMILES.
"""

from __future__ import annotations


def build_model(torch, *, fingerprint_bits: int = 4096, cddd_size: int = 512):
    from torch import nn

    class NeuraldecipherModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.regressor = nn.Sequential(
                nn.Linear(fingerprint_bits, 2048), nn.BatchNorm1d(2048), nn.ReLU(),
                nn.Linear(2048, 1024), nn.BatchNorm1d(1024), nn.ReLU(),
                nn.Linear(1024, 512), nn.BatchNorm1d(512), nn.ReLU(),
                nn.Linear(512, cddd_size), nn.Tanh(),
            )

        def encode(self, fingerprint):
            return self.regressor(fingerprint.float())

        def forward(self, fingerprint):
            return self.encode(fingerprint)

    return NeuraldecipherModel()


def log_cosh_loss(torch, prediction, target):
    """The logarithmic cosh regression loss used by Neuraldecipher."""
    difference = prediction - target
    return (difference + torch.nn.functional.softplus(-2.0 * difference) - torch.log(
        torch.tensor(2.0, device=difference.device, dtype=difference.dtype)
    )).mean()
