#!/usr/bin/env python3
"""Diagnose whole-molecule errors in a fixed-100 candidate generation run."""
from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter
from pathlib import Path

from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator, rdMolDescriptors


FINGERPRINT = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def parse_molecule(smiles: str | None):
    if not smiles:
        return None
    try:
        return Chem.MolFromSmiles(smiles)
    except Exception:
        return None


def summarize(path: Path, expected_inputs: int, candidates_per_input: int) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    grouped: dict[int, list[dict]] = {}
    for row in payload["results"]:
        grouped.setdefault(int(row["input_index"]), []).append(row)
    if set(grouped) != set(range(expected_inputs)):
        raise ValueError(f"{path}: expected {expected_inputs} ordered inputs")

    per_input = {}
    totals = Counter()
    max_similarities = []
    top10_similarities = []
    for index in range(expected_inputs):
        candidates = sorted(grouped[index], key=lambda row: int(row["candidate_index"]))
        if len(candidates) != candidates_per_input:
            raise ValueError(
                f"{path}: input {index} has {len(candidates)} candidates, "
                f"expected {candidates_per_input}"
            )
        reference_smiles = candidates[0].get("reference")
        reference = parse_molecule(reference_smiles)
        if reference is None:
            raise ValueError(f"{path}: invalid reference for input {index}")
        reference_key = Chem.MolToInchiKey(reference)
        reference_connectivity = reference_key.split("-")[0]
        reference_formula = rdMolDescriptors.CalcMolFormula(reference)
        reference_fp = FINGERPRINT.GetFingerprint(reference)

        valid_count = formula_count = 0
        exact_ranks = []
        connectivity_ranks = []
        similarities = []
        closest = None
        for rank, row in enumerate(candidates, 1):
            molecule = parse_molecule(row.get("smiles"))
            if molecule is None:
                continue
            valid_count += 1
            formula = rdMolDescriptors.CalcMolFormula(molecule)
            formula_match = formula == reference_formula
            formula_count += int(formula_match)
            key = Chem.MolToInchiKey(molecule)
            if key == reference_key:
                exact_ranks.append(rank)
            elif key.split("-")[0] == reference_connectivity:
                connectivity_ranks.append(rank)
            similarity = float(DataStructs.TanimotoSimilarity(
                reference_fp, FINGERPRINT.GetFingerprint(molecule)
            ))
            similarities.append((similarity, rank, formula_match, row.get("smiles")))
            if closest is None or similarity > closest[0]:
                closest = (similarity, rank, formula_match, row.get("smiles"))

        similarities.sort(key=lambda item: item[1])
        top10_max = max((item[0] for item in similarities if item[1] <= 10), default=0.0)
        max_similarity = closest[0] if closest else 0.0
        max_similarities.append(max_similarity)
        top10_similarities.append(top10_max)
        first_exact = min(exact_ranks) if exact_ranks else None
        if first_exact:
            category = "exact_in_pool"
        elif connectivity_ranks:
            category = "connectivity_match_stereo_or_representation_miss"
        elif max_similarity >= 0.85:
            category = "near_miss_morgan_ge_0.85"
        elif max_similarity >= 0.70:
            category = "near_miss_morgan_0.70_0.85"
        else:
            category = "distant_miss_morgan_lt_0.70"
        totals["exact_top1"] += int(first_exact == 1)
        totals["exact_top5"] += int(first_exact is not None and first_exact <= 5)
        totals["exact_top10"] += int(first_exact is not None and first_exact <= 10)
        totals["exact_pool"] += int(first_exact is not None)
        totals["connectivity_only_pool"] += int(bool(connectivity_ranks))
        totals["valid_candidates"] += valid_count
        totals["formula_matching_valid_candidates"] += formula_count
        per_input[str(index)] = {
            "exact_rank": first_exact,
            "connectivity_only_ranks": connectivity_ranks,
            "valid_candidates": valid_count,
            "formula_matching_valid_candidates": formula_count,
            "max_morgan_tanimoto": max_similarity,
            "max_morgan_tanimoto_rank": closest[1] if closest else None,
            "max_morgan_tanimoto_formula_match": closest[2] if closest else None,
            "max_morgan_tanimoto_top10": top10_max,
            "category": category,
        }

    candidates_total = expected_inputs * candidates_per_input
    valid_total = totals["valid_candidates"]
    source_metrics = payload.get("metrics", {})
    sampler_metric_names = (
        "validity", "uniqueness", "formula_match", "initial_validity",
        "initial_formula_match", "candidate_pool_oracle_hits",
        "candidate_pool_oracle_budget", "raw_connected_validity",
        "raw_connected_formula_at5", "decode_failure_counts",
        "initial_decode_failure_counts", "final_step_attempts_per_candidate",
    )
    return {
        "input": str(path),
        "protocol": {
            "inputs": expected_inputs,
            "candidates_per_input": candidates_per_input,
            "metric": "full InChIKey exact match; Morgan radius 2, 2048 bits for near-miss diagnosis",
            "rank_order": "candidate_index in saved ranked output",
        },
        "summary": {
            "exact_top1": totals["exact_top1"],
            "exact_top5": totals["exact_top5"],
            "exact_top10": totals["exact_top10"],
            "exact_candidate_pool": totals["exact_pool"],
            "connectivity_match_but_full_key_miss_pool": totals["connectivity_only_pool"],
            "ranked_unique_accepted_candidate_fraction": valid_total / candidates_total,
            "ranked_unique_accepted_candidates_total": valid_total,
            "ranked_unique_accepted_candidates_per_input_mean": valid_total / expected_inputs,
            "formula_match_fraction_within_ranked_unique_accepted": (
                totals["formula_matching_valid_candidates"] / valid_total if valid_total else 0.0
            ),
            "mean_best_morgan_tanimoto": statistics.mean(max_similarities),
            "median_best_morgan_tanimoto": statistics.median(max_similarities),
            "mean_best_morgan_tanimoto_top10": statistics.mean(top10_similarities),
            "best_similarity_histogram": {
                "lt_0.50": sum(value < 0.50 for value in max_similarities),
                "0.50_0.70": sum(0.50 <= value < 0.70 for value in max_similarities),
                "0.70_0.85": sum(0.70 <= value < 0.85 for value in max_similarities),
                "0.85_le_tanimoto_le_1.00": sum(
                    0.85 <= value <= 1.00 for value in max_similarities
                ),
            },
            "error_categories": dict(Counter(row["category"] for row in per_input.values())),
        },
        "sampler_metrics": {
            key: source_metrics[key] for key in sampler_metric_names if key in source_metrics
        },
        "per_input": per_input,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--inputs", type=int, default=64)
    parser.add_argument("--candidates", type=int, default=100)
    args = parser.parse_args()
    result = summarize(args.input, args.inputs, args.candidates)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
