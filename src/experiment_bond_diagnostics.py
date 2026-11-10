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
    checkpoints = {name: run_dir / f"seed{seed}" / name / "latest.pt"
                   for name in ("global_only", "full")}
    for path in checkpoints.values():
        if not path.is_file():
            raise FileNotFoundError(f"先完成对应模型训练: {path}")
    global_model, cfg, marginals = _model(checkpoints["global_only"], device)
    full_model, full_cfg, full_marginals = _model(checkpoints["full"], device)
    if not torch.allclose(marginals, full_marginals, atol=1e-6):
        raise ValueError("两组模型使用不同边类别先验，无法构造相同前向加噪图")
    if int(cfg.model.timesteps) != int(full_cfg.model.timesteps):
        raise ValueError("两组扩散步数不同")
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
    evaluated = 0
    with torch.inference_mode():
        for index, sample in enumerate(tqdm(dataset, total=max_molecules, desc="Shared-noise bond diagnostic")):
            if evaluated >= max_molecules:
                break
            batch = collate_fegdif_batch([sample])
            tensors = {name: batch[name].to(device) for name in ("X", "A", "S", "node_mask", "peak_mask")}
            conditions = {key: value.to(device) for key, value in batch["conditions"].items()}
            mask = pair_mask(tensors["node_mask"])
            encoded_global = global_model.encode_condition(tensors["X"], tensors["S"],
                                                           tensors["peak_mask"], tensors["node_mask"], conditions)
            encoded_full = full_model.encode_condition(tensors["X"], tensors["S"],
                                                       tensors["peak_mask"], tensors["node_mask"], conditions)
            for step in times:
                for draw in range(draws):
                    # Seed the forward draw once; both models consume the same E_t.
                    set_seed(seed + index * 1_000_003 + step * 1009 + draw)
                    step_tensor = torch.tensor([step], dtype=torch.long, device=device)
                    noisy = apply_noise(tensors["A"], schedule.get_alpha_bar_int(step_tensor),
                                        transition, tensors["node_mask"])
                    relative_time = step_tensor.float() / total_steps
                    predictions = {
                        "noisy": noisy,
                        "global_only": global_model.denoise(tensors["X"], noisy, tensors["node_mask"],
                                                             relative_time, encoded_global)["guided_probs"],
                    }
                    full_output = full_model.denoise(tensors["X"], noisy, tensors["node_mask"],
                                                    relative_time, encoded_full)
                    predictions["full_base"] = full_output["base_logits"].float().softmax(-1)
                    predictions["full_guided"] = full_output["guided_probs"]
                    for name, probabilities in predictions.items():
                        measured = scores_for(probabilities, tensors["A"], mask)
                        observations[(step, name)].append(measured)
            evaluated += 1
    if not evaluated:
        raise ValueError("验证注释子集中没有可解码的母体图")
    summary = {}
    for (step, name), rows in sorted(observations.items()):
        summary.setdefault(str(step), {})[name] = {
            key: float(np.nanmean([row[key] for row in rows]))
            for key in rows[0]
        }
    output = run_dir / "reports" / "validation"
    output.mkdir(parents=True, exist_ok=True)
    result = {"protocol": "same_clean_graph_same_forward_noise", "seed": seed,
              "molecules": evaluated, "draws": draws, "timesteps": times,
              "metrics": summary}
    (output / f"bond_diagnostics_seed{seed}.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for name in ("noisy", "global_only", "full_base", "full_guided"):
        for ax, metric in zip(axes, ("bond_ap", "nll")):
            ax.plot(times, [summary[str(step)][name][metric] for step in times], marker="o", label=name)
            ax.set(xlabel="Forward noise step t", ylabel=metric)
    axes[0].legend()
    fig.tight_layout()
    for suffix in ("png", "svg"):
        fig.savefig(output / f"bond_diagnostics_seed{seed}.{suffix}", dpi=180)
    plt.close(fig)
    print(f"真实图加噪诊断: {output / f'bond_diagnostics_seed{seed}.json'}", flush=True)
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
