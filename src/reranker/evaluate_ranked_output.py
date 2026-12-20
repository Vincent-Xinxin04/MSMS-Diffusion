"""Recompute the project's unified molecular metrics for a saved candidate order."""
from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from pathlib import Path

from src.metrics.molecular_metrics import (
    compute_group_exact_match_metrics,
    compute_validity_and_uniqueness,
    ranked_metrics,
    raw_generation_metrics,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True,
                        help="Saved candidate output with its .progress.jsonl file")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--skip-mces", action="store_true",
                        help="Skip exact MCES; all other project metrics are still computed")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")

    output_path = args.output
    payload = json.loads(output_path.read_text(encoding="utf-8"))
    budget = int(payload.get("metrics", {}).get("samples_per_input", 0))
    progress_path = Path(str(output_path) + ".progress.jsonl")
    with progress_path.open(encoding="utf-8") as stream:
        records = [json.loads(line) for line in stream if line.strip()]
    if not records or budget < 1:
        raise ValueError("empty progress or missing candidate budget")
    if [int(row.get("input_index", -1)) for row in records] != list(range(len(records))):
        raise ValueError("progress input indices are not contiguous and ordered")
    results = payload.get("results", [])
    if len(results) != len(records) * budget:
        raise ValueError("output candidate count does not match progress and budget")

    ranked_groups, raw_groups, references, formulas = [], [], [], []
    sampled_smiles, formula_matches = [], []
    initial_valid = initial_formula = detailed_failures = 0
    initial_failures, decode_failures = Counter(), Counter()
    inference_seconds = 0.0
    for index, record in enumerate(records):
        ranked = record.get("ranked_candidates", [])
        sampled = record.get("sampled_candidates", [])
        if len(ranked) != budget or len(sampled) != budget:
            raise ValueError(f"candidate budget mismatch at input {index}")
        output_group = results[index * budget:(index + 1) * budget]
        if any(int(row.get("input_index", -1)) != index
               or int(row.get("candidate_index", -1)) != rank
               for rank, row in enumerate(output_group)):
            raise ValueError(f"candidate order mismatch at input {index}")
        if [row.get("smiles") for row in output_group] != [row.get("smiles") for row in ranked]:
            raise ValueError(f"ranked output and progress disagree at input {index}")

        references.append(record.get("reference"))
        formulas.append(str(record["formula"]))
        ranked_groups.append([row.get("smiles") for row in ranked])
        raw_groups.append(sorted(sampled,
                                 key=lambda row: float(row.get("ranking_score") or 0.0),
                                 reverse=True))
        inference_seconds += float(record.get("sample_inference_seconds", 0.0))
        detailed_failures = max(detailed_failures,
                                int(record.get("detailed_failure_graphs_total", 0)))
        for candidate in sampled:
            sampled_smiles.append(candidate.get("raw_smiles"))
            formula_matches.append(bool(candidate.get("formula_match")))
            initial_valid += int(bool(candidate.get("initial_raw_valid")))
            initial_formula += int(bool(candidate.get("initial_formula_match")))
            if candidate.get("initial_failure"):
                initial_failures[candidate["initial_failure"]] += 1
            if candidate.get("raw_smiles") is None:
                diagnostic = candidate.get("decode_diagnostic") or {}
                key = f"{diagnostic.get('stage', 'unknown')}:{diagnostic.get('error_type') or 'unknown'}"
                decode_failures[key] += 1

    count = len(records)
    top1, topk, candidate_exact = compute_group_exact_match_metrics(
        ranked_groups, references, workers=args.workers, candidate_budget=budget)
    validity, uniqueness = compute_validity_and_uniqueness(sampled_smiles, workers=args.workers)
    metrics = dict(payload.get("metrics", {}))
    metrics.update({
        "validity": validity,
        "uniqueness": uniqueness,
        "formula_match": sum(formula_matches) / max(len(formula_matches), 1),
        "sampled_candidate_count": len(sampled_smiles),
        "initial_validity": initial_valid / max(len(sampled_smiles), 1),
        "initial_formula_match": initial_formula / max(len(sampled_smiles), 1),
        "initial_decode_failure_counts": dict(sorted(initial_failures.items())),
        "decode_failure_counts": dict(sorted(decode_failures.items())),
        "detailed_failure_graphs_saved": detailed_failures,
        "exact_match": top1,
        "top1_exact_match": top1,
        "topk_exact_match": topk,
        "candidate_exact_match": candidate_exact,
        "samples_per_input": budget,
    })
    metrics.update(ranked_metrics(
        ranked_groups, references, formulas,
        inference_seconds=inference_seconds / count,
        show_progress=True, compute_mces=not args.skip_mces, workers=args.workers))
    metrics.update(raw_generation_metrics(raw_groups, references, formulas,
                                          workers=args.workers))
    payload["metrics"] = metrics
    temporary = output_path.with_name(output_path.name + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                          encoding="utf-8")
    os.replace(temporary, output_path)
    print(json.dumps({"output": str(output_path), "spectra": count,
                      "metrics": metrics}, ensure_ascii=False))


if __name__ == "__main__":
    main()
