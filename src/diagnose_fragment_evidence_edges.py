"""One-checkpoint, same-noise fragment-evidence attribution on validation graphs."""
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
from src.experiment_bond_diagnostics import _model, scores_for
from src.experiment_report_nist20 import _paired_interval
from src.experiment_subset_nist20 import ROOT
from src.sample import _file_signature
from src.train import pair_mask
from src.utils import set_seed


MODES = ("normal", "zero", "rotate")
SELECTIVE_MODES = ("normal", "support", "support_valence")
RANKED_MODES = ("normal", "ranked_valence")


def edge_effects(probs: torch.Tensor, base: torch.Tensor, clean: torch.Tensor,
                 pair: torch.Tensor, atoms: torch.Tensor, model) -> dict[str, float]:
    """Measure bond changes on true edges, nonedges, and expected excess valence."""
    predicted = (1 - probs[..., 0]).float()
    original = (1 - base[..., 0]).float()
    difference = (predicted - original)[pair]
    true_edge = clean.argmax(-1)[pair] != 0
    orders = model.bond_order.to(probs.device)
    expected_valence = (probs.float() * orders).sum(-1).sum(-1)
    limits = (atoms.float() * model.max_valence).sum(-1)
    excess = (expected_valence - limits).clamp_min(0)
    return {
        "true_bond_probability_change": float(difference[true_edge].mean()) if true_edge.any() else 0.0,
        "nonbond_probability_change": float(difference[~true_edge].mean()) if (~true_edge).any() else 0.0,
        "mean_absolute_probability_change": float(difference.abs().mean()),
        "expected_excess_valence": float(excess.sum()),
        "expected_overvalent_atoms": float((excess > 1e-4).sum()),
    }


def support_effects(fragment: dict, clean: torch.Tensor, pair: torch.Tensor,
                    detailed: bool = False) -> dict[str, float]:
    scores = fragment["edge_support"].squeeze(-1)[pair].float()
    supported = scores > 0
    labels = clean.argmax(-1)[pair]
    true_edge = labels != 0
    result = {
        "supported_pair_fraction": float(supported.float().mean()),
        "supported_true_bond_fraction": float(supported[true_edge].float().mean()) if true_edge.any() else 0.0,
        "supported_nonbond_fraction": float(supported[~true_edge].float().mean()) if (~true_edge).any() else 0.0,
    }
    if detailed:
        from sklearn.metrics import average_precision_score, roc_auc_score
        scores_np = scores.cpu().numpy()
        labels_np = true_edge.cpu().numpy()
        prevalence = float(labels_np.mean())
        ap = float(average_precision_score(labels_np, scores_np)) if true_edge.any() else 0.0
        roc = float(roc_auc_score(labels_np, scores_np)) if true_edge.any() and (~true_edge).any() else 0.5
        top_m = np.argsort(-scores_np, kind="stable")[:int(labels_np.sum())]
        evidence = fragment["edge_evidence"][pair].float()[:, 1:]
        typed = true_edge & supported
        result.update({
            "bond_prevalence": prevalence,
            "support_ap": ap,
            "support_ap_lift": ap / prevalence if prevalence else 0.0,
            "support_roc_auc": roc,
            "support_top_m_recall": float(labels_np[top_m].mean()) if len(top_m) else 0.0,
            "support_true_median": float(scores[true_edge].median()) if true_edge.any() else 0.0,
            "support_nonbond_median": float(scores[~true_edge].median()) if (~true_edge).any() else 0.0,
            "support_true_q90": float(torch.quantile(scores[true_edge], 0.9)) if true_edge.any() else 0.0,
            "support_nonbond_q90": float(torch.quantile(scores[~true_edge], 0.9)) if (~true_edge).any() else 0.0,
            "projected_type_accuracy_on_supported_true_bonds": float(
                ((evidence[typed].argmax(-1) + 1) == labels[typed]).float().mean()
            ) if typed.any() else 0.0,
            "true_type_majority_baseline_on_supported": float(
                torch.bincount(labels[typed], minlength=evidence.shape[-1] + 1)[1:].max()
                / typed.sum()
            ) if typed.any() else 0.0,
        })
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-molecules", type=int, default=128)
    parser.add_argument("--draws", type=int, default=3)
    parser.add_argument("--timesteps", type=int, nargs="+", default=[1, 5, 10, 50, 250, 500])
    parser.add_argument("--selective", action="store_true",
                        help="对照 normal、support、support_valence 的逐键机制")
    parser.add_argument("--ranked", action="store_true",
                        help="对照 normal 与按投影支持度选择正向成键修正的 ranked_valence")
    parser.add_argument("--ranked-ratio", type=float, default=1.0,
                        help="可修正的原子对数相对基础模型预期键数的比例")
    parser.add_argument("--ranked-retain", type=float, default=0.0,
                        help="非 Top-M 原子对保留的正向成键修正比例，0..1")
    parser.add_argument("--ranked-valence-weight", type=float, default=1.0,
                        help="新增超价惩罚强度，0 可单独检查门控")
    parser.add_argument("--support-scores", action="store_true",
                        help="额外诊断连续投影支持度的真实键辨别力；自动开启 --selective")
    parser.add_argument("--run-dir", type=Path,
                        default=ROOT / "checkpoints" / "experiment_nist20_third_cascade_fullencoder_v2")
    parser.add_argument("--data-dir", type=Path,
                        default=ROOT / "checkpoints" / "experiment_nist20_third" / "data")
    args = parser.parse_args()
    if args.support_scores:
        args.selective = True
    if args.ranked and (not np.isfinite(args.ranked_ratio) or args.ranked_ratio <= 0):
        parser.error("--ranked-ratio 必须是有限正数")
    if args.ranked and (not np.isfinite(args.ranked_retain) or not 0 <= args.ranked_retain <= 1
                        or not np.isfinite(args.ranked_valence_weight) or args.ranked_valence_weight < 0):
        parser.error("--ranked-retain 必须在 0..1，--ranked-valence-weight 必须是有限非负数")
    if args.max_molecules < 1 or args.draws < 1:
        parser.error("max-molecules 和 draws 必须大于零")
    checkpoint = args.run_dir / f"seed{args.seed}" / "cascade_supervised" / "latest.pt"
    annotation = args.data_dir / "validation_annotation.jsonl.gz"
    for path in (checkpoint, annotation):
        if not path.is_file():
            raise FileNotFoundError(path)
    if not torch.cuda.is_available() or args.gpu >= torch.cuda.device_count():
        raise ValueError(f"GPU {args.gpu} 不可用")
    device = torch.device(f"cuda:{args.gpu}")
    model, cfg, marginals = _model(checkpoint, device)
    total_steps = int(cfg.model.timesteps)
    if any(step < 1 or step > total_steps for step in args.timesteps):
        parser.error(f"timesteps 必须在 1..{total_steps}")
    schedule, transition = build_edge_transition(
        str(cfg.model.noise_schedule), total_steps, marginals)
    dataset = FEGDiffAnnotationDataset(
        annotation_path=str(annotation), atom_types=list(cfg.dataset.atom_types),
        num_bond_types=int(cfg.dataset.num_bond_types), max_peaks=int(cfg.dataset.max_peaks),
        max_candidates_per_peak=int(cfg.dataset.get("max_candidates_per_peak", 16)),
        max_mappings_per_candidate=int(cfg.dataset.get("max_mappings_per_candidate", 16)),
        retain_unannotated=True,
    )
    observations = defaultdict(lambda: defaultdict(list))
    modes = (("normal",) if args.support_scores else RANKED_MODES if args.ranked
             else SELECTIVE_MODES if args.selective else MODES)
    evaluated = 0
    try:
        with torch.inference_mode():
            for index, sample in enumerate(tqdm(dataset, total=args.max_molecules,
                                                desc="Same-noise evidence intervention")):
                if index >= args.max_molecules:
                    break
                batch = collate_fegdif_batch([sample])
                values = {key: batch[key].to(device) for key in
                          ("X", "A", "S", "node_mask", "peak_mask")}
                conditions = {key: value.to(device) for key, value in batch["conditions"].items()}
                encoded = model.encode_condition(values["X"], values["S"],
                                                 values["peak_mask"], values["node_mask"], conditions)
                pair = pair_mask(values["node_mask"])
                for step in args.timesteps:
                    for draw in range(args.draws):
                        set_seed(args.seed + index * 1_000_003 + step * 1009 + draw)
                        t = torch.tensor([step], dtype=torch.long, device=device)
                        noisy = apply_noise(values["A"], schedule.get_alpha_bar_int(t),
                                            transition, values["node_mask"])
                        relative_time = t.float() / total_steps
                        projected_scores = None
                        for mode in modes:
                            model.cfg.fragment_evidence_control = mode if not (args.selective or args.ranked) else "normal"
                            model.cfg.selective_fragment_guidance = mode if (args.selective or args.ranked) and mode != "normal" else "none"
                            if args.ranked:
                                model.cfg.ranked_support_ratio = args.ranked_ratio
                                model.cfg.ranked_positive_retain = args.ranked_retain
                                model.cfg.ranked_valence_weight = args.ranked_valence_weight
                            output = model.denoise(values["X"], noisy, values["node_mask"],
                                                   relative_time, encoded)
                            measured = scores_for(output["guided_probs"], values["A"], pair)
                            measured.update(edge_effects(
                                output["guided_probs"], output["base_probs"],
                                values["A"], pair, values["X"], model))
                            if args.selective or args.ranked:
                                if args.support_scores and projected_scores is None:
                                    projected_scores = support_effects(
                                        output["fragment_graph"], values["A"], pair, detailed=True)
                                measured.update(projected_scores if projected_scores is not None else
                                                support_effects(output["fragment_graph"], values["A"], pair))
                            observations[(step, mode)][index].append(measured)
                evaluated += 1
    finally:
        dataset.close() if hasattr(dataset, "close") else None
    if evaluated == 0:
        raise ValueError("没有可评估的验证分子")
    keys = next(iter(next(iter(observations.values())).values()))[0].keys()
    summary, paired = {}, {}
    for step in args.timesteps:
        summary[str(step)] = {}
        paired[str(step)] = {}
        for mode in modes:
            rows = observations[(step, mode)]
            summary[str(step)][mode] = {
                key: float(np.nanmean([entry[key] for draw_rows in rows.values()
                                       for entry in draw_rows])) for key in keys
            }
        for mode in modes[1:]:
            paired[str(step)][f"{mode}_minus_normal" if (args.selective or args.ranked) else f"normal_minus_{mode}"] = {
                key: _paired_interval([
                    (1 if (args.selective or args.ranked) else -1) * (
                        float(np.nanmean([row[key] for row in observations[(step, mode)][index]]))
                        - float(np.nanmean([row[key] for row in observations[(step, "normal")][index]])))
                    for index in range(evaluated)
                ], args.seed)
                for key in ("bond_ap", "top_m_recall", "nll",
                            "true_bond_probability_change", "nonbond_probability_change",
                            "expected_excess_valence")
            }
    support_score_tests = {}
    if args.support_scores:
        for step in args.timesteps:
            rows = observations[(step, "normal")]
            support_score_tests[str(step)] = {
                "ap_minus_prevalence": _paired_interval([
                    float(np.mean([row["support_ap"] - row["bond_prevalence"] for row in rows[index]]))
                    for index in range(evaluated)
                ], args.seed),
                "roc_auc_minus_random": _paired_interval([
                    float(np.mean([row["support_roc_auc"] - 0.5 for row in rows[index]]))
                    for index in range(evaluated)
                ], args.seed),
            }
    result = {
        "protocol": "same_checkpoint_same_clean_graph_same_forward_noise",
        "checkpoint": str(checkpoint.resolve()), "seed": args.seed,
        "molecules": evaluated, "draws": args.draws,
        "timesteps": args.timesteps, "modes": modes,
        "ranked_settings": ({"ratio": args.ranked_ratio, "retain": args.ranked_retain,
                              "valence_weight": args.ranked_valence_weight} if args.ranked else None),
        "inputs": {"checkpoint": _file_signature(str(checkpoint)),
                   "annotation": _file_signature(str(annotation))},
        "metrics": summary, "paired": paired,
        "support_score_tests": support_score_tests,
        "note": "Validation graph is used only to draw noisy edges and score predictions; it is not a model condition. This is not a free-generation metric.",
    }
    prefix = ("fragment_support_scores" if args.support_scores else
              "ranked_guidance_edges" if args.ranked else
              "selective_guidance_edges" if args.selective else "fragment_evidence_edges")
    setting = (f"_r{args.ranked_ratio:g}_keep{args.ranked_retain:g}_vw{args.ranked_valence_weight:g}"
               if args.ranked else "")
    destination = args.run_dir / "diagnostics" / f"{prefix}_seed{args.seed}_n{evaluated}{setting}.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                           encoding="utf-8")
    if args.support_scores:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        steps = args.timesteps
        rows = [summary[str(step)]["normal"] for step in steps]
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        axes[0].plot(steps, [row["support_ap"] for row in rows], marker="o", label="support AP")
        axes[0].plot(steps, [row["bond_prevalence"] for row in rows], marker="o", label="prevalence")
        axes[0].set(ylabel="Bond ranking AP")
        axes[0].legend()
        axes[1].plot(steps, [row["support_roc_auc"] for row in rows], marker="o")
        axes[1].axhline(0.5, color="gray", linestyle="--")
        axes[1].set(ylabel="Support ROC AUC")
        axes[2].plot(steps, [row["support_true_median"] for row in rows], marker="o", label="true bonds")
        axes[2].plot(steps, [row["support_nonbond_median"] for row in rows], marker="o", label="nonbonds")
        axes[2].set(ylabel="Median projected support")
        axes[2].legend()
        for ax in axes:
            ax.set(xlabel="Forward noise step")
        fig.tight_layout()
        for extension in ("png", "svg"):
            fig.savefig(destination.with_suffix("." + extension), dpi=180)
        plt.close(fig)
    print(f"逐键证据诊断: {destination}", flush=True)
    for step in args.timesteps:
        values = summary[str(step)]
        if args.support_scores:
            row = values["normal"]
            print(f"t={step}: support AP={row['support_ap']:.4f}, "
                  f"prevalence={row['bond_prevalence']:.4f}, "
                  f"ROC AUC={row['support_roc_auc']:.4f}, "
                  f"true coverage={row['supported_true_bond_fraction']:.3f}, "
                  f"nonbond coverage={row['supported_nonbond_fraction']:.3f}", flush=True)
            continue
        print(f"t={step}: " + ", ".join(
            f"{mode} AP={values[mode]['bond_ap']:.4f}, "
            f"非键 Δp={values[mode]['nonbond_probability_change']:.4f}, "
            f"超价={values[mode]['expected_excess_valence']:.4f}"
            for mode in modes), flush=True)


if __name__ == "__main__":
    main()
