"""Measure whether fragment support predicts true bonds and changes denoising decisions."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from src.datasets.fegdif_dataset import FEGDiffAnnotationDataset, collate_fegdif_batch
from src.diffusion.diffusion_utils import apply_noise
from src.diffusion.noise_schedule import build_edge_transition
from src.models.diffusion_model import FEGDiffModel
from src.audit.oracle_fragment import build_oracle_fragment
from src.audit.audit_fragment_evidence_quality import _iter_sample_window
from src.utils import experiment_signature, load_checkpoint, load_config


def _auc(scores: np.ndarray, labels: np.ndarray) -> float | None:
    positives = int(labels.sum())
    negatives = len(labels) - positives
    if not positives or not negatives:
        return None
    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    sorted_labels = labels[order]
    positive_rank_sum = 0.0
    start = 0
    while start < len(order):
        stop = start + 1
        while stop < len(order) and sorted_scores[stop] == sorted_scores[start]:
            stop += 1
        positive_rank_sum += float(sorted_labels[start:stop].sum()) * (start + stop + 1) / 2
        start = stop
    return (positive_rank_sum - positives * (positives + 1) / 2) / (positives * negatives)


def _to_device(value, device: torch.device):
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, dict):
        return {key: _to_device(item, device) for key, item in value.items()}
    return value


def _source_conditioned_outcomes(truth, base, guided, mask):
    """Summarize teacher-forced correction changes on a selected edge stratum."""
    base_class = base.argmax(-1)
    guided_class = guided.argmax(-1)
    base_wrong = base_class != truth
    guided_wrong = guided_class != truth
    base_nll = -base.gather(1, truth[:, None]).clamp_min(1e-8).log().squeeze(-1)
    guided_nll = -guided.gather(1, truth[:, None]).clamp_min(1e-8).log().squeeze(-1)
    selected = mask.bool()
    return {
        "pairs": int(selected.sum()),
        "true_bonds": int((selected & (truth != 0)).sum()),
        "base_wrong": int((selected & base_wrong).sum()),
        "fixed": int((selected & base_wrong & ~guided_wrong).sum()),
        "harmed": int((selected & ~base_wrong & guided_wrong).sum()),
        "changed": int((selected & (base_class != guided_class)).sum()),
        "base_nll_sum": float(base_nll[selected].sum()),
        "guided_nll_sum": float(guided_nll[selected].sum()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--shard-index", type=int, required=True)
    parser.add_argument("--num-shards", type=int, required=True)
    parser.add_argument("--max-samples", type=int, default=200)
    parser.add_argument("--skip-samples", type=int, default=0)
    parser.add_argument("--timesteps", type=int, nargs="+", default=[300, 100, 20])
    parser.add_argument(
        "--diagnostic-input-index", type=int, default=None,
        help="为指定输入索引额外保存所有原子对的碎片置信度、证据、修正量和概率",
    )
    parser.add_argument(
        "--oracle-evidence", action="store_true",
        help="诊断时用 annotation 的真实局部正键证据替换预测碎片分支；仅限验证诊断",
    )
    parser.add_argument("--set", nargs="*", default=[],
                        help="临时覆盖模型配置；例如 model.correction_time_gate_enabled=true")
    args = parser.parse_args()
    if (not 0 <= args.shard_index < args.num_shards
            or args.max_samples < 1 or args.skip_samples < 0):
        parser.error("invalid shard or sample count")
    cfg = load_config(str(args.config.parent), args.config.name, overrides=args.set)
    signed_evidence = bool(cfg.model.get("signed_fragment_evidence_enabled", False))
    total_steps = int(cfg.model.timesteps)
    if any(not 1 <= step <= total_steps for step in args.timesteps):
        parser.error("timesteps must lie in [1, model.timesteps]")
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    marginals = payload["model"]["marginals"]
    model = FEGDiffModel(cfg, marginals, device).to(device)
    load_checkpoint(model, str(args.checkpoint))
    model.eval()
    model.projection_reliability_diagnostics = True
    if args.oracle_evidence and str(cfg.model.ablation) not in (
        "cascade_unsupervised", "cascade_supervised"
    ):
        parser.error("--oracle-evidence requires a cascade checkpoint")
    schedule, transition = build_edge_transition(str(cfg.model.noise_schedule), total_steps, model.marginals)
    dataset = FEGDiffAnnotationDataset(
        str(args.annotations), list(cfg.dataset.atom_types),
        num_bond_types=int(cfg.dataset.num_bond_types), max_peaks=int(cfg.dataset.max_peaks),
        max_candidates_per_peak=int(cfg.dataset.get("max_candidates_per_peak", 16)),
        max_mappings_per_candidate=int(cfg.dataset.get("max_mappings_per_candidate", 16)),
        shuffle=False, retain_unannotated=True,
        kekulize_aromatic_bonds=bool(cfg.dataset.get("kekulize_aromatic_bonds", False)),
    )
    totals = {step: defaultdict(float) for step in args.timesteps}
    source_totals = {
        step: {
            name: defaultdict(float) for name in (
                "all_projected_positive",
                "high_mapping_confidence_multi_peak",
                "other_projected_positive",
            )
        }
        for step in args.timesteps
    }
    per_spectrum = []
    audited_indices = []
    bond_class_names = ["no_bond", "single", "double", "triple", "aromatic"]
    with torch.inference_mode():
        for index, sample in _iter_sample_window(
            dataset.iter_all(), args.skip_samples, args.max_samples
        ):
            if index % args.num_shards != args.shard_index:
                continue
            audited_indices.append(index)
            batch = _to_device(collate_fegdif_batch([sample]), device)
            n = int(batch["num_atoms"][0])
            valid = torch.triu(torch.ones(n, n, dtype=torch.bool, device=device), diagonal=1)
            pair_rows, pair_cols = valid.nonzero(as_tuple=True)
            atom_type_ids = batch["X"][0, :n].argmax(-1).detach().cpu().tolist()
            atom_symbols = [str(cfg.dataset.atom_types[int(atom_id)]) for atom_id in atom_type_ids]
            truth = batch["A"][0, :n, :n].argmax(-1)[valid]
            labels = (truth != 0).cpu().numpy().astype(np.int8)
            for step in args.timesteps:
                torch.manual_seed(42 + index * 503 + step)
                t_int = torch.tensor([step], device=device)
                noisy = apply_noise(batch["A"], schedule.get_alpha_bar_int(t_int), transition, batch["node_mask"])
                if args.oracle_evidence:
                    encoded = model.encode_condition(
                        batch["X"], batch["S"], batch["peak_mask"],
                        batch["node_mask"], batch["conditions"],
                        skip_fragment_encoder=True,
                    )
                    oracle_fragment, oracle_coverage = build_oracle_fragment(
                        sample,
                        batch["X"],
                        hidden_dim=int(cfg.model.hidden_dim),
                        bond_dim=int(cfg.dataset.num_bond_types),
                        max_local_nodes=int(cfg.model.get("fragment_local_nodes", 32)),
                        exclude_precursor=bool(
                            cfg.model.get("fragment_supervision_exclude_precursor", False)
                        ),
                        device=device,
                        include_negative_evidence=signed_evidence,
                    )
                    result = model.denoise(
                        batch["X"], noisy, batch["node_mask"],
                        t_int.float() / total_steps, encoded,
                        fragment_override=oracle_fragment,
                    )
                else:
                    oracle_coverage = None
                    result = model(
                        batch["X"], noisy, batch["S"], batch["peak_mask"],
                        batch["node_mask"], t_int.float() / total_steps,
                        conditions=batch["conditions"], supervision=None,
                    )
                base = result["base_probs"][0, :n, :n][valid].float()
                guided = result["guided_probs"][0, :n, :n][valid].float()
                support_name = "edge_total_support" if signed_evidence else "edge_support"
                support = result["fragment_graph"].get(
                    support_name, result["fragment_graph"]["edge_support"]
                )[0, :n, :n, 0][valid].float()
                fragment_graph = result["fragment_graph"]
                mapping_confidence = fragment_graph.get("edge_mapping_confidence")
                independent_peak_count = fragment_graph.get("edge_independent_peak_count")
                projected_positive = (-torch.expm1(-support)).clamp(0, 1) >= 0.5
                if mapping_confidence is not None and independent_peak_count is not None:
                    mapping_confidence = mapping_confidence[0, :n, :n, 0][valid].float()
                    independent_peak_count = independent_peak_count[0, :n, :n, 0][valid].float()
                    high_mapping_confidence_multi_peak = (
                        projected_positive
                        & (independent_peak_count >= 3.0)
                        & (mapping_confidence >= 0.5)
                        & (mapping_confidence < 0.75)
                    )
                else:
                    high_mapping_confidence_multi_peak = torch.zeros_like(
                        projected_positive
                    )
                base_class = base.argmax(-1)
                guided_class = guided.argmax(-1)
                base_wrong = base_class != truth
                guided_wrong = guided_class != truth
                truth_presence = truth != 0
                base_presence = base_class != 0
                guided_presence = guided_class != 0
                false_negative = (truth != 0) & (base_class == 0)
                row = totals[step]
                row["samples"] += 1
                row["pairs"] += len(truth)
                row["true_bonds"] += int((truth != 0).sum())
                row["base_wrong"] += int(base_wrong.sum())
                row["guided_wrong"] += int(guided_wrong.sum())
                row["changed"] += int((base_class != guided_class).sum())
                row["fixed"] += int((base_wrong & ~guided_wrong).sum())
                row["harmed"] += int((~base_wrong & guided_wrong).sum())
                for prefix, predicted in (("base", base_presence), ("guided", guided_presence)):
                    row[f"{prefix}_presence_tp"] += int((predicted & truth_presence).sum())
                    row[f"{prefix}_presence_fp"] += int((predicted & ~truth_presence).sum())
                    row[f"{prefix}_presence_fn"] += int((~predicted & truth_presence).sum())
                    row[f"{prefix}_presence_tn"] += int((~predicted & ~truth_presence).sum())
                true_bond_count = int(truth_presence.sum())
                base_bond_pred = truth_presence & base_presence
                guided_bond_pred = truth_presence & guided_presence
                row["base_bond_type_correct"] += int(
                    ((base_class == truth) & truth_presence).sum()
                )
                row["guided_bond_type_correct"] += int(
                    ((guided_class == truth) & truth_presence).sum()
                )
                row["base_bond_type_correct_when_predicted_bond"] += int(
                    ((base_class == truth) & base_bond_pred).sum()
                )
                row["guided_bond_type_correct_when_predicted_bond"] += int(
                    ((guided_class == truth) & guided_bond_pred).sum()
                )
                row["base_true_bond_predicted_bond"] += int(base_bond_pred.sum())
                row["guided_true_bond_predicted_bond"] += int(guided_bond_pred.sum())
                row["true_bond_count"] += true_bond_count
                # Class transitions expose whether correction learns the right
                # bond type or merely flips the bond/no-bond decision.
                changed = base_class != guided_class
                for target in range(base.shape[-1]):
                    target_mask = truth == target
                    row[f"truth_class_{target}"] += int(target_mask.sum())
                    row[f"fixed_target_{target}"] += int((base_wrong & ~guided_wrong & target_mask).sum())
                    row[f"harmed_target_{target}"] += int((~base_wrong & guided_wrong & target_mask).sum())
                    for predicted in range(base.shape[-1]):
                        row[f"base_confusion_{target}_{predicted}"] += int(
                            (target_mask & (base_class == predicted)).sum()
                        )
                        row[f"guided_confusion_{target}_{predicted}"] += int(
                            (target_mask & (guided_class == predicted)).sum()
                        )
                        row[f"changed_target_{target}_guided_{predicted}"] += int(
                            (changed & target_mask & (guided_class == predicted)).sum()
                        )
                row["changed_on_supported_pair"] += int((changed & (support > 1e-6)).sum())
                row["changed_on_unsupported_pair"] += int((changed & (support <= 1e-6)).sum())
                support_edges = (0.0, 1e-6, 1e-3, 1e-2, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0, float("inf"))
                for bin_index, (low, high) in enumerate(zip(support_edges[:-1], support_edges[1:])):
                    in_bin = (support >= low) & (support < high)
                    row[f"support_bin_{bin_index}_pairs"] += int(in_bin.sum())
                    row[f"support_bin_{bin_index}_true_bonds"] += int((in_bin & (truth != 0)).sum())
                    base_absent = in_bin & (base_class == 0)
                    row[f"support_bin_{bin_index}_base_absent"] += int(base_absent.sum())
                    row[f"support_bin_{bin_index}_base_missed_bonds"] += int((base_absent & (truth != 0)).sum())
                    new_bond = base_absent & (guided_class != 0)
                    row[f"support_bin_{bin_index}_new_bonds"] += int(new_bond.sum())
                    row[f"support_bin_{bin_index}_new_bonds_correct"] += int((new_bond & (truth != 0)).sum())
                row["base_false_negative"] += int(false_negative.sum())
                row["supported_false_negative"] += int((false_negative & (support > 1e-6)).sum())
                base_nll = -base.gather(1, truth[:, None]).clamp_min(1e-8).log()
                guided_nll = -guided.gather(1, truth[:, None]).clamp_min(1e-8).log()
                tv = (base - guided).abs().sum(-1).mul(0.5)
                row["base_nll_sum"] += float(base_nll.sum())
                row["guided_nll_sum"] += float(guided_nll.sum())
                row["tv_sum"] += float(tv.sum())
                source_masks = {
                    "all_projected_positive": projected_positive,
                    "high_mapping_confidence_multi_peak": high_mapping_confidence_multi_peak,
                    "other_projected_positive": (
                        projected_positive & ~high_mapping_confidence_multi_peak
                    ),
                }
                for source_name, source_mask in source_masks.items():
                    source_row = source_totals[step][source_name]
                    source_counts = _source_conditioned_outcomes(
                        truth, base, guided, source_mask
                    )
                    for key, value in source_counts.items():
                        source_row[key] += value
                auc = _auc(support.cpu().numpy(), labels)
                if auc is not None:
                    row["support_auc_sum"] += auc
                    row["support_auc_count"] += 1
                changed_positions = changed.nonzero(as_tuple=False).flatten().tolist()
                edge_changes = []
                for pair_index in changed_positions:
                    atom_i, atom_j = int(pair_rows[pair_index]), int(pair_cols[pair_index])
                    truth_class = int(truth[pair_index])
                    base_label = int(base_class[pair_index])
                    guided_label = int(guided_class[pair_index])
                    base_correct = base_label == truth_class
                    guided_correct = guided_label == truth_class
                    outcome = (
                        "fixed" if not base_correct and guided_correct else
                        "harmed" if base_correct and not guided_correct else
                        "still_wrong" if not guided_correct else "changed_but_still_correct"
                    )
                    edge_changes.append({
                        "atom_i": atom_i,
                        "atom_j": atom_j,
                        "element_i": atom_symbols[atom_i],
                        "element_j": atom_symbols[atom_j],
                        "truth_class": truth_class,
                        "truth_bond": bond_class_names[truth_class]
                            if truth_class < len(bond_class_names) else str(truth_class),
                        "base_class": base_label,
                        "base_bond": bond_class_names[base_label]
                            if base_label < len(bond_class_names) else str(base_label),
                        "guided_class": guided_label,
                        "guided_bond": bond_class_names[guided_label]
                            if guided_label < len(bond_class_names) else str(guided_label),
                        "outcome": outcome,
                        "support": float(support[pair_index]),
                        "base_true_probability": float(base[pair_index, truth_class]),
                        "guided_true_probability": float(guided[pair_index, truth_class]),
                        "base_predicted_probability": float(base[pair_index, base_label]),
                        "guided_predicted_probability": float(guided[pair_index, guided_label]),
                        "base_probabilities": [float(value) for value in base[pair_index]],
                        "guided_probabilities": [float(value) for value in guided[pair_index]],
                    })
                edge_diagnostics = None
                if args.diagnostic_input_index == index:
                    def pair_feature(name):
                        value = fragment_graph.get(name)
                        if value is None:
                            return None
                        selected = value[0, :n, :n][pair_rows, pair_cols]
                        if selected.ndim == 1:
                            return [float(item) for item in selected]
                        return [[float(item) for item in row] for row in selected]

                    diagnostic_features = {
                        name: pair_feature(name) for name in (
                            "edge_evidence", "edge_mapping_confidence",
                            "edge_local_bond_presence_confidence",
                            "edge_local_bond_confidence", "edge_supporting_peak_count",
                            "edge_cross_peak_consistency",
                        )
                    }

                    explicit = result.get("explicit_positive_fragment_correction")
                    explicit_pairs = None
                    if explicit is not None:
                        selected = explicit[0, :n, :n][pair_rows, pair_cols]
                        if selected.ndim == 1:
                            explicit_pairs = [float(item) for item in selected]
                        else:
                            explicit_pairs = [[float(item) for item in row] for row in selected]
                    diagnostics = []
                    for pair_index, (atom_i, atom_j) in enumerate(zip(
                            pair_rows.detach().cpu().tolist(),
                            pair_cols.detach().cpu().tolist())):
                        diagnostics.append({
                            "atom_i": int(atom_i), "atom_j": int(atom_j),
                            "element_i": atom_symbols[int(atom_i)],
                            "element_j": atom_symbols[int(atom_j)],
                            "truth_class": int(truth[pair_index]),
                            "truth_bond": bond_class_names[int(truth[pair_index])],
                            "base_class": int(base_class[pair_index]),
                            "guided_class": int(guided_class[pair_index]),
                            "support": float(support[pair_index]),
                            "base_probabilities": [float(v) for v in base[pair_index]],
                            "guided_probabilities": [float(v) for v in guided[pair_index]],
                            "explicit_positive_correction": explicit_pairs[pair_index]
                                if explicit_pairs is not None else None,
                            "edge_evidence": diagnostic_features["edge_evidence"][pair_index]
                                if diagnostic_features["edge_evidence"] is not None else None,
                            "edge_mapping_confidence": diagnostic_features["edge_mapping_confidence"][pair_index]
                                if diagnostic_features["edge_mapping_confidence"] is not None else None,
                            "edge_local_bond_presence_confidence": diagnostic_features[
                                "edge_local_bond_presence_confidence"][pair_index]
                                if diagnostic_features["edge_local_bond_presence_confidence"] is not None else None,
                            "edge_local_bond_confidence": diagnostic_features["edge_local_bond_confidence"][pair_index]
                                if diagnostic_features["edge_local_bond_confidence"] is not None else None,
                            "edge_supporting_peak_count": diagnostic_features["edge_supporting_peak_count"][pair_index]
                                if diagnostic_features["edge_supporting_peak_count"] is not None else None,
                            "edge_cross_peak_consistency": diagnostic_features["edge_cross_peak_consistency"][pair_index]
                                if diagnostic_features["edge_cross_peak_consistency"] is not None else None,
                        })
                    edge_diagnostics = diagnostics
                per_spectrum.append({
                    "input_index": index,
                    "sample_id": sample.get("sample_id", index),
                    "formula": sample.get("formula"),
                    "timestep": int(step),
                    "pairs": int(len(truth)),
                    "true_bonds": int((truth != 0).sum()),
                    "base_wrong": int(base_wrong.sum()),
                    "guided_wrong": int(guided_wrong.sum()),
                    "changed": int(changed.sum()),
                    "fixed": int((base_wrong & ~guided_wrong).sum()),
                    "harmed": int((~base_wrong & guided_wrong).sum()),
                    "base_false_negative": int(false_negative.sum()),
                    "supported_false_negative": int((false_negative & (support > 1e-6)).sum()),
                    "changed_on_supported_pair": int((changed & (support > 1e-6)).sum()),
                    "changed_on_unsupported_pair": int((changed & (support <= 1e-6)).sum()),
                    "base_nll_mean": float(base_nll.mean()),
                    "guided_nll_mean": float(guided_nll.mean()),
                    "tv_mean": float(tv.mean()),
                    "support_auc": auc,
                    "oracle_coverage": oracle_coverage,
                    "changed_edges": edge_changes,
                    "edge_diagnostics": edge_diagnostics,
                })
    output = {
        "protocol": (
            "Teacher-forced noisy parent graphs; validation labels used only for post-forward audit; "
            + ("oracle true-mapping local bonds passed as a diagnostic override; includes no-bond pairs "
               "when signed_fragment_evidence_enabled is true."
               if args.oracle_evidence else "no annotation mappings passed to model inference.")
        ),
        "checkpoint": str(args.checkpoint), "max_samples": args.max_samples,
        "skip_samples": args.skip_samples,
        "sample_start_index": min(audited_indices) if audited_indices else args.skip_samples,
        "sample_stop_index": max(audited_indices) + 1 if audited_indices else args.skip_samples,
        "shard_index": args.shard_index, "num_shards": args.num_shards,
        "oracle_evidence": bool(args.oracle_evidence),
        "signed_evidence_enabled": signed_evidence,
        "experiment": experiment_signature(cfg),
        "timesteps": {
            str(step): {
                **dict(totals[step]),
                "source_conditioned_outcomes": {
                    name: dict(row) for name, row in source_totals[step].items()
                },
            }
            for step in args.timesteps
        },
        "per_spectrum": per_spectrum,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({step: {key: totals[step][key] for key in ("samples", "changed", "fixed", "harmed")} for step in args.timesteps}))


if __name__ == "__main__":
    main()
