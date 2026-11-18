"""Teacher-forced bond-probability comparison on identical noisy graphs.

This is a mechanism diagnostic, not a free-generation metric. The validation
ground truth is used only to create E_t and score predictions.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from tqdm.auto import tqdm

from src.datasets.fegdif_dataset import FEGDiffAnnotationDataset, collate_fegdif_batch
from src.diffusion.diffusion_utils import apply_noise
from src.diffusion.noise_schedule import build_edge_transition
from src.models.diffusion_model import FEGDiffModel
from src.train import pair_mask
from src.utils import load_checkpoint, load_config, set_seed


def average_precision(scores: np.ndarray, labels: np.ndarray) -> float:
    positives = int(labels.sum())
    if positives == 0:
        return float("nan")
    order = np.argsort(-scores, kind="stable")
    hits = labels[order].astype(np.float64)
    precision = np.cumsum(hits) / np.arange(1, len(hits) + 1)
    return float((precision * hits).sum() / positives)


def scores_for(probabilities: torch.Tensor, clean: torch.Tensor,
               mask: torch.Tensor) -> dict[str, float]:
    selected = probabilities[mask].float().clamp_min(1e-8)
    labels = clean[mask].argmax(-1)
    if not len(labels):
        raise ValueError("分子没有有效无序原子对")
    bond_labels = (labels != 0).cpu().numpy()
    bond_prob = (1 - selected[:, 0]).cpu().numpy()
    count = max(int(bond_labels.sum()), 1)
    order = np.argsort(-bond_prob, kind="stable")[:count]
    return {
        "nll": float(-selected.gather(1, labels[:, None]).log().mean()),
        "positive_nll": float(-selected[labels != 0].gather(
            1, labels[labels != 0, None]).log().mean()) if (labels != 0).any() else float("nan"),
        "bond_brier": float(np.mean((bond_prob - bond_labels) ** 2)),
        "bond_ap": average_precision(bond_prob, bond_labels),
        "top_m_recall": float(bond_labels[order].sum() / count),
        "expected_bonds": float(bond_prob.sum()),
        "true_bonds": float(bond_labels.sum()),
    }


def ring_edge_mask(clean: torch.Tensor, node_mask: torch.Tensor) -> torch.Tensor:
    """Return the upper-triangle true-bond mask for edges in graph cycles."""
    labels = clean[0].argmax(-1).detach().cpu().numpy()
    n = int(node_mask[0].sum().item())
    adjacency = [[] for _ in range(n)]
    edges = set()
    for left in range(n):
        for right in range(left + 1, n):
            if labels[left, right] != 0:
                adjacency[left].append(right)
                adjacency[right].append(left)
                edges.add((left, right))

    discovered = [-1] * n
    low = [0] * n
    bridges = set()
    clock = 0

    def visit(vertex: int, parent: int) -> None:
        nonlocal clock
        discovered[vertex] = low[vertex] = clock
        clock += 1
        for neighbor in adjacency[vertex]:
            if neighbor == parent:
                continue
            if discovered[neighbor] < 0:
                visit(neighbor, vertex)
                low[vertex] = min(low[vertex], low[neighbor])
                if low[neighbor] > discovered[vertex]:
                    bridges.add((min(vertex, neighbor), max(vertex, neighbor)))
            else:
                low[vertex] = min(low[vertex], discovered[neighbor])

    for vertex in range(n):
        if discovered[vertex] < 0:
            visit(vertex, -1)

    result = torch.zeros_like(clean[..., 0], dtype=torch.bool)
    for left, right in edges - bridges:
        result[0, left, right] = True
    return result


def stratified_scores(probabilities: torch.Tensor, clean: torch.Tensor,
                      mask: torch.Tensor, ring_mask: torch.Tensor) -> dict:
    """Count bond-type confusions and recovery of ring and non-ring bonds."""
    selected = probabilities[mask].float()
    labels = clean[mask].argmax(-1)
    predicted = selected.argmax(-1)
    classes = int(clean.shape[-1])
    confusion = torch.bincount(
        (labels * classes + predicted).cpu(), minlength=classes * classes
    ).reshape(classes, classes)
    ring = ring_mask[mask]
    bonded = labels != 0
    nonring = bonded & ~ring
    nonbond = ~bonded

    def subgroup(indices: torch.Tensor) -> dict[str, float]:
        count = int(indices.sum().item())
        if not count:
            return {"count": 0, "predicted_bond": 0, "bond_probability_sum": 0.0}
        return {
            "count": count,
            "predicted_bond": int((predicted[indices] != 0).sum().item()),
            "bond_probability_sum": float((1 - selected[indices, 0]).sum().item()),
        }

    return {
        "confusion_matrix": confusion.tolist(),
        "true_class_probability_sums": [
            float(selected[labels == cls, cls].sum().item()) for cls in range(classes)
        ],
        "ring_bonds": subgroup(ring),
        "nonring_bonds": subgroup(nonring),
        "nonbonds": subgroup(nonbond),
    }


def summarize_stratified(rows: list[dict], class_names: list[str]) -> dict:
    classes = len(class_names)
    confusion = np.zeros((classes, classes), dtype=np.int64)
    probability_sums = np.zeros(classes, dtype=np.float64)
    groups = {name: {"count": 0, "predicted_bond": 0, "bond_probability_sum": 0.0}
              for name in ("ring_bonds", "nonring_bonds", "nonbonds")}
    for row in rows:
        confusion += np.asarray(row["confusion_matrix"], dtype=np.int64)
        probability_sums += np.asarray(row["true_class_probability_sums"], dtype=np.float64)
        for name, values in row.items():
            if name not in groups:
                continue
            for key in groups[name]:
                groups[name][key] += values[key]
    class_metrics = {}
    for cls, name in enumerate(class_names):
        count = int(confusion[cls].sum())
        class_metrics[name] = {
            "count": count,
            "exact_recall": float(confusion[cls, cls] / count) if count else float("nan"),
            "mean_probability_of_true_class": float(probability_sums[cls] / count) if count else float("nan"),
        }
    group_metrics = {}
    for name, values in groups.items():
        count = values["count"]
        group_metrics[name] = {
            "count": count,
            "predicted_bond_rate": float(values["predicted_bond"] / count) if count else float("nan"),
            "mean_bond_probability": float(values["bond_probability_sum"] / count) if count else float("nan"),
        }
    return {"bond_type_confusion_matrix": confusion.tolist(),
            "bond_type_names": class_names, "bond_type_metrics": class_metrics,
            "ring_strata": group_metrics}


def _model(checkpoint: Path, device: torch.device):
    cfg = load_config(str(checkpoint.parent), "run_config.yaml")
    payload = torch.load(checkpoint, map_location="cpu")
    marginals = payload["model"]["marginals"].float()
    model = FEGDiffModel(cfg, marginals, device).to(device)
    load_checkpoint(model, str(checkpoint))
    model.eval()
    return model, cfg, marginals


def diagnose(run_dir: Path, seed: int, gpu: int, max_molecules: int,
             draws: int, times: list[int], data_dir: Path | None = None) -> dict:
    run_dir = Path(run_dir)
    data_dir = Path(data_dir) if data_dir is not None else run_dir / "data"
    device = torch.device(f"cuda:{gpu}" if torch.cuda.is_available() else "cpu")
    names = ("global_only", "cascade_masked", "cascade_unsupervised", "cascade_supervised")
    checkpoints = {name: run_dir / f"seed{seed}" / name / "latest.pt" for name in names}
    for path in checkpoints.values():
        if not path.is_file():
            raise FileNotFoundError(f"先完成对应模型训练: {path}")
    loaded = {name: _model(checkpoint, device) for name, checkpoint in checkpoints.items()}
    global_model, cfg, marginals = loaded["global_only"]
    for name, (_, compared_cfg, compared_marginals) in loaded.items():
        if not torch.allclose(marginals, compared_marginals, atol=1e-6):
            raise ValueError(f"{name} 使用不同边类别先验")
        if int(cfg.model.timesteps) != int(compared_cfg.model.timesteps):
            raise ValueError(f"{name} 使用不同扩散步数")
    total_steps = int(cfg.model.timesteps)
    if any(step < 1 or step > total_steps for step in times):
        raise ValueError(f"诊断时间必须在 1..{total_steps}")
    schedule, transition = build_edge_transition(str(cfg.model.noise_schedule), total_steps, marginals)
    dataset = FEGDiffAnnotationDataset(
        annotation_path=str(data_dir / "validation_annotation.jsonl.gz"),
        atom_types=list(cfg.dataset.atom_types),
        num_bond_types=int(cfg.dataset.num_bond_types),
        max_peaks=int(cfg.dataset.max_peaks),
        max_candidates_per_peak=int(cfg.dataset.get("max_candidates_per_peak", 16)),
        max_mappings_per_candidate=int(cfg.dataset.get("max_mappings_per_candidate", 16)),
        retain_unannotated=True,
    )
    observations = defaultdict(list)
    stratified_observations = defaultdict(list)
    bond_type_names = ["none", "single", "double", "triple", "aromatic"][:int(cfg.dataset.num_bond_types)]
    evaluated = 0
    with torch.inference_mode():
        for index, sample in enumerate(tqdm(dataset, total=max_molecules, desc="Shared-noise bond diagnostic")):
            if evaluated >= max_molecules:
                break
            batch = collate_fegdif_batch([sample])
            tensors = {name: batch[name].to(device) for name in ("X", "A", "S", "node_mask", "peak_mask")}
            conditions = {key: value.to(device) for key, value in batch["conditions"].items()}
            mask = pair_mask(tensors["node_mask"])
            ring_mask = ring_edge_mask(tensors["A"], tensors["node_mask"])
            encoded = {name: model.encode_condition(
                tensors["X"], tensors["S"], tensors["peak_mask"], tensors["node_mask"], conditions
            ) for name, (model, _, _) in loaded.items()}
            for step in times:
                for draw in range(draws):
                    # Seed the forward draw once; both models consume the same E_t.
                    set_seed(seed + index * 1_000_003 + step * 1009 + draw)
                    step_tensor = torch.tensor([step], dtype=torch.long, device=device)
                    noisy = apply_noise(tensors["A"], schedule.get_alpha_bar_int(step_tensor),
                                        transition, tensors["node_mask"])
                    relative_time = step_tensor.float() / total_steps
                    predictions = {"noisy": noisy}
                    for name, (model, _, _) in loaded.items():
                        output = model.denoise(tensors["X"], noisy, tensors["node_mask"],
                                               relative_time, encoded[name])
                        predictions[name] = output["guided_probs"]
                        if name == "cascade_supervised":
                            predictions["cascade_base"] = output["base_probs"]
                    for name, probabilities in predictions.items():
                        measured = scores_for(probabilities, tensors["A"], mask)
                        observations[(step, name)].append(measured)
                        stratified_observations[(step, name)].append(
                            stratified_scores(probabilities, tensors["A"], mask, ring_mask)
                        )
            evaluated += 1
    if not evaluated:
        raise ValueError("验证注释子集中没有可解码的母体图")
    summary = {}
    for (step, name), rows in sorted(observations.items()):
        summary.setdefault(str(step), {})[name] = {
            key: float(np.nanmean([row[key] for row in rows]))
            for key in rows[0]
        }
    stratified_summary = defaultdict(dict)
    for (step, name), rows in sorted(stratified_observations.items()):
        stratified_summary[str(step)][name] = summarize_stratified(rows, bond_type_names)
    output = run_dir / "reports" / "validation"
    output.mkdir(parents=True, exist_ok=True)
    result = {"protocol": "same_clean_graph_same_forward_noise", "seed": seed,
              "molecules": evaluated, "draws": draws, "timesteps": times,
              "metrics": summary, "stratified_metrics": dict(stratified_summary)}
    (output / f"bond_diagnostics_detailed_seed{seed}.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for name in ("noisy", *names, "cascade_base"):
        for ax, metric in zip(axes, ("bond_ap", "nll")):
            ax.plot(times, [summary[str(step)][name][metric] for step in times], marker="o", label=name)
            ax.set(xlabel="Forward noise step t", ylabel=metric)
    axes[0].legend()
    fig.tight_layout()
    for suffix in ("png", "svg"):
        fig.savefig(output / f"bond_diagnostics_detailed_seed{seed}.{suffix}", dpi=180)
    plt.close(fig)
    print(f"真实图加噪诊断: {output / f'bond_diagnostics_detailed_seed{seed}.json'}", flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gpu", type=int, default=2)
    parser.add_argument("--max-molecules", type=int, default=128)
    parser.add_argument("--draws", type=int, default=3)
    parser.add_argument("--timesteps", type=int, nargs="+", default=[1, 5, 10, 50, 250, 500])
    args = parser.parse_args()
    diagnose(args.run_dir, args.seed, args.gpu, args.max_molecules, args.draws,
             args.timesteps, args.data_dir)


if __name__ == "__main__":
    main()
