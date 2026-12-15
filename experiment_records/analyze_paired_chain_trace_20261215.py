#!/usr/bin/env python3
"""Summarize paired reverse-chain graph diagnostics for Stage2proj arms."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path


METRICS = (
    "bond_f1",
    "bond_precision",
    "bond_recall",
    "bond_type_accuracy_on_true_bonds",
    "exact_graph_under_element_symmetry",
    "false_positive_bonds",
    "false_negative_bonds",
)


def read_progress(path: Path) -> tuple[dict, int]:
    values = {}
    spectra = set()
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            record = json.loads(line)
            input_index = int(record["input_index"])
            spectra.add(input_index)
            for trace in record.get("chain_trace", []):
                step = int(trace["step"])
                for candidate in trace.get("reference_candidates", []):
                    candidate_index = int(candidate["candidate_index"])
                    key = (input_index, candidate_index, step)
                    for stage in ("reference_before", "reference_after"):
                        metrics = candidate.get(stage)
                        if metrics:
                            values[(key, stage)] = metrics
    return values, len(spectra)


def read_final_metrics(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    metrics = payload.get("metrics", payload)
    return {key: value for key, value in metrics.items()
            if key.startswith(("Accuracy@", "candidate_pool_oracle_", "top1_exact_match",
                               "topk_exact_match", "reference_count", "spectrum_count",
                               "samples_per_input", "Formula Consistency"))}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--control", type=Path, required=True,
                        help="control samples.json.progress.jsonl")
    parser.add_argument("--treatment", type=Path, required=True,
                        help="treatment samples.json.progress.jsonl")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    control, control_spectra = read_progress(args.control)
    treatment, treatment_spectra = read_progress(args.treatment)
    common_keys = sorted(set(control) & set(treatment))
    deltas: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for key in common_keys:
        (input_index, candidate_index, step), stage = key
        for metric in METRICS:
            if metric in control[key] and metric in treatment[key]:
                group = f"step_{step}_{stage}"
                deltas[group][metric].append(
                    float(treatment[key][metric]) - float(control[key][metric])
                )

    paired_summary = {}
    for group, metrics in sorted(deltas.items(), reverse=True):
        paired_summary[group] = {}
        for metric, differences in metrics.items():
            paired_summary[group][metric] = {
                "n_paired_candidate_traces": len(differences),
                "mean_treatment_minus_control": sum(differences) / len(differences),
                "improved_count": sum(value > 1e-12 for value in differences),
                "worsened_count": sum(value < -1e-12 for value in differences),
                "unchanged_count": sum(abs(value) <= 1e-12 for value in differences),
            }

    result = {
        "protocol": {
            "paired_by": "input_index, candidate_index, reverse_step, before/after stage",
            "candidate_budget": 8,
            "trace_steps": [500, 375, 250, 125, 50, 1],
            "reference_mapping": "best exhaustive element-preserving atom permutation, capped at 100000",
            "reference_mapping_is_exact_only_within_the_enumerated_symmetry_space": True,
        },
        "coverage": {
            "control_completed_spectra": control_spectra,
            "treatment_completed_spectra": treatment_spectra,
            "paired_metric_rows": len(common_keys),
        },
        "control_final_metrics": read_final_metrics(args.control.with_name("samples.json")),
        "treatment_final_metrics": read_final_metrics(args.treatment.with_name("samples.json")),
        "paired_chain_deltas": paired_summary,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                           encoding="utf-8")
    print(json.dumps({
        "output": str(args.output),
        "coverage": result["coverage"],
        "control_final_metrics": result["control_final_metrics"],
        "treatment_final_metrics": result["treatment_final_metrics"],
        "paired_chain_deltas": result["paired_chain_deltas"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
