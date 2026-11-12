"""Batchwise encoder losses must match the previous per-spectrum definitions."""
import numpy as np
import torch
import torch.nn.functional as F

from src.train_global_spectrum_encoder import (
    augment, augmented_peak_loss, cross_energy_peak_loss, matching_peak_indices,
)


def test_augmentation_keeps_valid_peaks_and_one_mask_per_eligible_spectrum():
    torch.manual_seed(17)
    original = torch.tensor([
        [True, True, True, True],
        [True, True, False, False],
        [True, False, False, False],
    ])
    batch = {"peaks": torch.ones(3, 4, 2), "peak_mask": original}
    augmented, masked = augment(batch, dropout=0.5, jitter=0.1)
    counts = augmented["peak_mask"].sum(-1)
    assert (counts >= torch.minimum(original.sum(-1), torch.full_like(counts, 2))).all()
    assert torch.equal(masked.sum(-1), (counts >= 3).long())
    assert not (masked & ~augmented["peak_mask"]).any()
    assert torch.equal(batch["peak_mask"], original)


def test_batched_peak_augmentation_matches_rowwise_reference():
    torch.manual_seed(21)
    first = F.normalize(torch.randn(4, 5, 8), dim=-1).detach().requires_grad_()
    second = F.normalize(torch.randn(4, 5, 8), dim=-1).detach().requires_grad_()
    valid = torch.tensor([
        [True, True, True, False, False],
        [True, False, False, False, False],
        [True, True, True, True, True],
        [False, False, False, False, False],
    ])
    expected = []
    for row in range(4):
        indices = torch.where(valid[row])[0]
        if len(indices) < 2:
            continue
        logits = first[row, indices] @ second[row, indices].T / 0.1
        target = torch.arange(len(indices))
        expected.append((F.cross_entropy(logits, target) +
                         F.cross_entropy(logits.T, target)) / 2)
    actual = augmented_peak_loss(first, second, valid, 0.1)
    reference = torch.stack(expected).mean()
    assert torch.allclose(actual, reference, atol=1e-6)
    expected_gradient = torch.autograd.grad(reference, (first, second), retain_graph=True)
    actual_gradient = torch.autograd.grad(actual, (first, second))
    assert all(torch.allclose(a, b, atol=1e-6) for a, b in zip(actual_gradient, expected_gradient))


def test_batched_cross_energy_matches_pairwise_reference():
    torch.manual_seed(31)
    z = F.normalize(torch.randn(4, 4, 8), dim=-1).detach().requires_grad_()
    masses = ([100.0, 150.0, 200.0, 0.0], [100.0001, 150.0001, 200.0001, 0.0],
              [40.0, 80.0, 0.0, 0.0], [40.0001, 80.0001, 0.0, 0.0])
    metadata = []
    for index, values in enumerate(masses):
        mask = np.asarray([value > 0 for value in values])
        metadata.append({"peaks": np.stack([values, [1.0] * 4], axis=-1),
                         "peak_mask": mask, "precursor_type": "[M+H]+",
                         "ion_mode": 1, "instrument_type": "HCD", "instrument": 1,
                         "energy_text": "20" if index % 2 == 0 else "30"})
    reference = []
    for group in range(2):
        a, b = metadata[2 * group:2 * group + 2]
        matches = matching_peak_indices(a, b)
        scores = z[2 * group, :int(a["peak_mask"].sum())] @ \
                 z[2 * group + 1, :int(b["peak_mask"].sum())].T / 0.1
        left = torch.tensor([i for i, _ in matches])
        right = torch.tensor([j for _, j in matches])
        reference.append((F.cross_entropy(scores[left], right) +
                          F.cross_entropy(scores.T[right], left)) / 2)
    actual, matched = cross_energy_peak_loss(
        z, torch.tensor(np.stack([item["peak_mask"] for item in metadata])),
        metadata, np.zeros(2, dtype=bool), 0.1,
    )
    assert matched == 5
    reference_loss = torch.stack(reference).mean()
    assert torch.allclose(actual, reference_loss, atol=1e-6)
    expected_gradient = torch.autograd.grad(reference_loss, z, retain_graph=True)[0]
    actual_gradient = torch.autograd.grad(actual, z)[0]
    assert torch.allclose(actual_gradient, expected_gradient, atol=1e-6)
