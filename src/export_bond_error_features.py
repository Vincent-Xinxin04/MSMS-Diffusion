"""Export frozen-model features for conditional missed-bond calibration."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from src.datasets.fegdif_dataset import FEGDiffAnnotationDataset, collate_fegdif_batch
from src.diffusion.diffusion_utils import apply_noise
from src.diffusion.noise_schedule import build_edge_transition
from src.models.diffusion_model import FEGDiffModel
from src.utils import load_checkpoint, load_config


FEATURE_NAMES = [
    "t_normalized", "base_p0", "base_p1", "base_p2", "base_p3", "base_p4",
    "fragment_e0", "fragment_e1", "fragment_e2", "fragment_e3", "fragment_e4",
    "log1p_support", "parent_membership_i", "parent_membership_j",
    "parent_boundary_i", "parent_boundary_j",
    "atom_type_min", "atom_type_max", "base_expected_valence_i",
    "base_expected_valence_j", "base_remaining_valence_i",
    "base_remaining_valence_j", "noisy_edge_class",
]


def to_device(value, device):
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, dict):
        return {key: to_device(item, device) for key, item in value.items()}
    return value


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--shard-index", type=int, required=True)
    parser.add_argument("--num-shards", type=int, required=True)
    parser.add_argument("--max-samples", type=int, required=True)
    parser.add_argument("--timesteps", type=int, nargs="+", default=[300, 100, 20])
    args = parser.parse_args()
    if not 0 <= args.shard_index < args.num_shards or args.max_samples < 1:
        parser.error("invalid shard or sample count")
    cfg = load_config(str(args.config.parent), args.config.name)
    total_steps = int(cfg.model.timesteps)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = FEGDiffModel(cfg, payload["model"]["marginals"], device).to(device)
    load_checkpoint(model, str(args.checkpoint))
    model.eval()
    schedule, transition = build_edge_transition(str(cfg.model.noise_schedule), total_steps, model.marginals)
    dataset = FEGDiffAnnotationDataset(
        str(args.annotations), list(cfg.dataset.atom_types),
        num_bond_types=int(cfg.dataset.num_bond_types), max_peaks=int(cfg.dataset.max_peaks),
        max_candidates_per_peak=int(cfg.dataset.get("max_candidates_per_peak", 16)),
        max_mappings_per_candidate=int(cfg.dataset.get("max_mappings_per_candidate", 16)),
        shuffle=False, retain_unannotated=True,
        kekulize_aromatic_bonds=bool(cfg.dataset.get("kekulize_aromatic_bonds", False)),
    )
    features, labels, spectrum_indices, steps = [], [], [], []
    with torch.inference_mode():
        for index, sample in enumerate(dataset.iter_all()):
            if index >= args.max_samples:
                break
            if index % args.num_shards != args.shard_index:
                continue
            batch = to_device(collate_fegdif_batch([sample]), device)
            n = int(batch["num_atoms"][0])
            valid = torch.triu(torch.ones(n, n, dtype=torch.bool, device=device), diagonal=1)
            truth = batch["A"][0, :n, :n].argmax(-1)[valid]
            for step in args.timesteps:
                torch.manual_seed(42 + index * 503 + step)
                t_int = torch.tensor([step], device=device)
                noisy = apply_noise(batch["A"], schedule.get_alpha_bar_int(t_int), transition, batch["node_mask"])
                out = model(
                    batch["X"], noisy, batch["S"], batch["peak_mask"], batch["node_mask"],
                    t_int.float() / total_steps, conditions=batch["conditions"], supervision=None,
                )
                base = out["base_probs"][0, :n, :n][valid].float()
                keep = base.argmax(-1) == 0
                if not bool(keep.any()):
                    continue
                fragment = out["fragment_graph"]
                evidence = fragment["edge_evidence"][0, :n, :n][valid][keep].float()
                support = fragment["edge_support"][0, :n, :n, 0][valid][keep].float()
                rows, cols = valid.nonzero(as_tuple=True)
                rows, cols = rows[keep], cols[keep]
                membership = fragment["parent_membership"][0, :n].float()
                boundary = fragment["parent_boundary"][0, :n].float()
                atom_type_probs = fragment["parent_atom_types"][0, :n].float()
                atom_type = atom_type_probs.argmax(-1).float()
                atom_limit = (atom_type_probs * model.max_valence).sum(-1)
                all_base = out["base_probs"][0, :n, :n].float()
                expected_valence = (all_base * model.bond_order).sum(-1).sum(-1)
                remaining_valence = atom_limit - expected_valence
                noisy_class = noisy[0, :n, :n].argmax(-1)[valid][keep].float()
                count = int(keep.sum())
                columns = [
                    torch.full((count, 1), step / total_steps, device=device), base[keep], evidence,
                    support.clamp_min(0).log1p().unsqueeze(-1),
                    membership[rows, None], membership[cols, None],
                    boundary[rows, None], boundary[cols, None],
                    torch.minimum(atom_type[rows], atom_type[cols]).unsqueeze(-1),
                    torch.maximum(atom_type[rows], atom_type[cols]).unsqueeze(-1),
                    expected_valence[rows, None], expected_valence[cols, None],
                    remaining_valence[rows, None], remaining_valence[cols, None],
                    noisy_class.unsqueeze(-1),
                ]
                feature = torch.cat(columns, -1)
                if feature.shape[-1] != len(FEATURE_NAMES):
                    raise RuntimeError(f"feature width {feature.shape[-1]} != {len(FEATURE_NAMES)}")
                features.append(feature.cpu().numpy().astype(np.float32))
                labels.append((truth[keep] != 0).cpu().numpy().astype(np.uint8))
                spectrum_indices.append(np.full(count, index, dtype=np.int32))
                steps.append(np.full(count, step, dtype=np.int16))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output, features=np.concatenate(features), labels=np.concatenate(labels),
        spectrum_indices=np.concatenate(spectrum_indices), steps=np.concatenate(steps),
        feature_names=np.asarray(FEATURE_NAMES),
    )
    print(args.output, len(np.concatenate(labels)), int(np.concatenate(labels).sum()))


if __name__ == "__main__":
    main()
