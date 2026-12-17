"""Measure per-loss gradient alignment on fixed training batches without updates."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

import torch


def _flatten_gradients(gradients, parameters):
    pieces = []
    for gradient, parameter in zip(gradients, parameters):
        if gradient is None:
            pieces.append(torch.zeros_like(parameter, dtype=torch.float32).reshape(-1))
        else:
            pieces.append(gradient.detach().float().reshape(-1))
    return torch.cat(pieces) if pieces else torch.zeros(0)


def _gradient_summary(vector: torch.Tensor) -> dict[str, float | int]:
    return {
        "parameter_elements": int(vector.numel()),
        "l2_norm": float(vector.norm().item()),
        "nonzero_fraction": float((vector != 0).float().mean().item()) if vector.numel() else 0.0,
    }


def _cosine(left: torch.Tensor, right: torch.Tensor) -> float:
    denominator = left.norm() * right.norm()
    if denominator <= 1e-12:
        return 0.0
    return float(torch.dot(left, right).div(denominator).item())


def main() -> None:
    from src.audit_fragment_slot_graph import _seeded_reservoir_sample
    from src.datasets.fegdif_dataset import FEGDiffAnnotationDataset, collate_fegdif_batch
    from src.diffusion.diffusion_utils import apply_noise
    from src.diffusion.noise_schedule import build_edge_transition
    from src.models.diffusion_model import FEGDiffModel
    from src.utils import load_checkpoint, load_config

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--batches", type=int, default=4)
    parser.add_argument("--sample-seed", type=int, default=43)
    parser.add_argument("--noise-seed", type=int, default=10043)
    parser.add_argument("--timestep", type=int, default=100)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.batch_size < 1 or args.batches < 1:
        parser.error("--batch-size and --batches must be positive")

    cfg = load_config(str(args.config.parent), args.config.name)
    cfg.model.ablation = "cascade_supervised"
    cfg.train.training_stage = "fragment_pretrain"
    cfg.model.fragment_candidate_slot_matching_enabled = True
    cfg.model.fragment_candidate_conditioned_relation_loss_enabled = False
    cfg.model.fragment_local_active_loss_weight = 0.5
    cfg.model.fragment_component_gradients_for_diagnostics = True
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = FEGDiffModel(cfg, payload["model"]["marginals"], device).to(device)
    load_checkpoint(model, str(args.checkpoint))
    model.eval()
    model.backbone.requires_grad_(False)
    model.global_spectrum_encoder.requires_grad_(False)
    model.edge_corrector.requires_grad_(False)
    model.fragment_relation_encoder.requires_grad_(True)

    dataset = FEGDiffAnnotationDataset(
        str(args.annotations), list(cfg.dataset.atom_types),
        num_bond_types=int(cfg.dataset.num_bond_types),
        max_peaks=int(cfg.dataset.max_peaks),
        max_candidates_per_peak=int(cfg.dataset.get("max_candidates_per_peak", 16)),
        max_mappings_per_candidate=int(cfg.dataset.get("max_mappings_per_candidate", 16)),
        shuffle=False, retain_unannotated=True,
        kekulize_aromatic_bonds=bool(cfg.dataset.get("kekulize_aromatic_bonds", False)),
    )
    selected, population = _seeded_reservoir_sample(
        dataset._iter_records(shard=False), args.batch_size * args.batches,
        args.sample_seed,
    )
    samples = []
    source_indices = []
    for record_index, record in selected:
        sample = dataset._to_sample(record)
        if sample is not None:
            samples.append(sample)
            source_indices.append(int(record_index))
    if len(samples) < args.batch_size:
        raise RuntimeError(f"Only {len(samples)} usable samples were materialized")

    schedule, transition = build_edge_transition(
        str(cfg.model.noise_schedule), int(cfg.model.timesteps), payload["model"]["marginals"]
    )
    timestep = min(max(int(args.timestep), 1), int(cfg.model.timesteps))
    shared_parameters = [
        parameter for name, parameter in model.named_parameters()
        if parameter.requires_grad and name.startswith("fragment_relation_encoder.")
        and any(token in name for token in (
            "slot_query", "slot_seed", "local_position", "local_init",
            "local_message", "local_norm",
        ))
    ]
    if not shared_parameters:
        raise RuntimeError("No shared local-fragment encoder parameters were selected")
    component_names = (
        "fragment_local_active_component_loss",
        "fragment_local_bond_presence_loss",
        "fragment_local_bond_type_loss",
        "fragment_local_atom_type_component_loss",
        "fragment_membership_loss",
    )
    per_batch = []
    for batch_index in range(min(args.batches, len(samples) // args.batch_size)):
        chunk = samples[batch_index * args.batch_size:(batch_index + 1) * args.batch_size]
        batch = collate_fegdif_batch(chunk)
        for key, value in list(batch.items()):
            if isinstance(value, torch.Tensor):
                batch[key] = value.to(device)
        batch["conditions"] = {
            key: value.to(device) for key, value in batch.get("conditions", {}).items()
        }
        t_int = torch.full((args.batch_size,), timestep, dtype=torch.long, device=device)
        t = t_int.float() / int(cfg.model.timesteps)
        torch.manual_seed(args.noise_seed + batch_index)
        noisy_edges = apply_noise(
            batch["A"], schedule.get_alpha_bar_int(t_int), transition,
            batch["node_mask"],
        )
        output = model(
            batch["X"], noisy_edges, batch["S"], batch["peak_mask"],
            batch["node_mask"], t, conditions=batch.get("conditions"),
            supervision=batch,
        )
        vectors = {}
        losses = {}
        for name in component_names:
            loss = output[name]
            if not loss.requires_grad:
                continue
            gradients = torch.autograd.grad(
                loss, shared_parameters, retain_graph=True, allow_unused=True,
            )
            vectors[name] = _flatten_gradients(gradients, shared_parameters)
            losses[name] = float(loss.detach().float().item())
        pairwise = {
            f"{left}|{right}": _cosine(vectors[left], vectors[right])
            for left in vectors for right in vectors if left < right
        }
        per_batch.append({
            "batch_index": batch_index,
            "source_record_indices": source_indices[
                batch_index * args.batch_size:(batch_index + 1) * args.batch_size
            ],
            "supervised_peaks": float(output["fragment_supervised_peaks"].item()),
            "supervised_mappings": float(output["fragment_supervised_mappings"].item()),
            "losses": losses,
            "shared_gradient_norms": {
                name: _gradient_summary(vector) for name, vector in vectors.items()
            },
            "pairwise_shared_gradient_cosines": pairwise,
        })
        del output, vectors, noisy_edges
        if device.type == "cuda":
            torch.cuda.empty_cache()

    result = {
        "protocol": {
            "checkpoint": str(args.checkpoint),
            "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
            "annotations": str(args.annotations),
            "population_records": population,
            "requested_batches": args.batches,
            "batch_size": args.batch_size,
            "sample_seed": args.sample_seed,
            "noise_seed": args.noise_seed,
            "timestep": timestep,
            "candidate_slot_matching_enabled": True,
            "parameters_updated": False,
            "shared_parameters": int(sum(p.numel() for p in shared_parameters)),
            "shared_parameter_selection": [
                "slot_query", "slot_seed", "local_position", "local_init",
                "local_message", "local_norm",
            ],
        },
        "batches": per_batch,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "batches": len(per_batch),
        "shared_parameters": result["protocol"]["shared_parameters"],
        "output": str(args.output),
        "mean_pairwise_shared_gradient_cosines": {
            key: sum(batch["pairwise_shared_gradient_cosines"].get(key, 0.0) for batch in per_batch)
            / max(len(per_batch), 1)
            for key in sorted({
                key for batch in per_batch
                for key in batch["pairwise_shared_gradient_cosines"]
            })
        },
    }, indent=2))


if __name__ == "__main__":
    main()
