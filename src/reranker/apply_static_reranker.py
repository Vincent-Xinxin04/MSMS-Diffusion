"""Apply an explicitly weighted, ranking-only score to saved molecular candidates.

This module does not generate, repair, add, or remove candidates. Feature weights
must be selected on validation data and recorded with the resulting output.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np


DEFAULT_WEIGHTS = {
    "base": 1.0,
    "fragment_mean": 0.0,
    "fragment_coverage": 0.0,
    "fragment_bond_logp": 0.0,
    "frequency": 0.0,
    "fit_stability": 0.0,
}


def _finite(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _percentiles(values: list[float | None]) -> np.ndarray:
    """Within-spectrum percentile scores, preserving ties and missingness."""
    valid = [(i, v) for i, v in enumerate(values) if v is not None]
    result = np.full(len(values), 0.5, dtype=np.float64)
    if not valid:
        return result
    array = np.asarray([v for _, v in valid], dtype=np.float64)
    order = np.argsort(array, kind="stable")
    ranks = np.empty(len(array), dtype=np.float64)
    ranks[order] = np.arange(len(array), dtype=np.float64)
    if len(array) > 1:
        ranks /= len(array) - 1
    for (index, _), rank in zip(valid, ranks):
        result[index] = rank
    return result


def score_group(candidates: list[dict[str, Any]], weights: dict[str, float]) -> list[float]:
    """Score one spectrum's candidate rows using only inference-time fields."""
    smiles = [str(c.get("smiles") or "") for c in candidates]
    counts = Counter(s for s in smiles if s)
    raw_fit = [_finite(c.get("raw_fit_score")) for c in candidates]
    base = [_finite(c.get("ranking_score")) for c in candidates]
    # The candidate outputs may omit raw_fit_score in older runs. In that case
    # a constant stability feature contributes no ordering information.
    mean_by_smiles: dict[str, float] = {}
    std_by_smiles: dict[str, float] = {}
    for s in counts:
        group = [v for c, v in zip(candidates, raw_fit) if c.get("smiles") == s and v is not None]
        if group:
            mean_by_smiles[s] = float(np.mean(group))
            std_by_smiles[s] = float(np.std(group))
    stability = [
        (mean_by_smiles[s] - std_by_smiles[s]) if s in mean_by_smiles else None
        for s in smiles
    ]
    features = {
        "base": _percentiles(base),
        "fragment_mean": _percentiles([_finite(c.get("fragment_support_mean")) for c in candidates]),
        "fragment_coverage": _percentiles([_finite(c.get("fragment_support_coverage")) for c in candidates]),
        "fragment_bond_logp": _percentiles([_finite(c.get("fragment_bond_type_logp")) for c in candidates]),
        "frequency": _percentiles([float(counts.get(s, 0)) if s else None for s in smiles]),
        "fit_stability": _percentiles(stability),
    }
    return [
        float(sum(weights.get(name, 0.0) * values[i] for name, values in features.items()))
        for i in range(len(candidates))
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-output", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True,
                        help="JSON object with normalized feature weights")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source = json.loads(args.source_output.read_text(encoding="utf-8"))
    weights = json.loads(args.weights.read_text(encoding="utf-8"))
    unknown = set(weights) - set(DEFAULT_WEIGHTS)
    if unknown:
        raise ValueError(f"unknown score features: {sorted(unknown)}")
    weights = {**DEFAULT_WEIGHTS, **{k: float(v) for k, v in weights.items()}}
    if not any(v != 0.0 for v in weights.values()):
        raise ValueError("at least one feature weight must be nonzero")
    budget = int(source.get("metrics", {}).get("samples_per_input", 0))
    results = source.get("results", [])
    progress_path = Path(str(args.source_output) + ".progress.jsonl")
    progress = [json.loads(line) for line in progress_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if budget < 1 or len(results) != budget * len(progress):
        raise ValueError("source output and progress candidate counts do not match")
    if [int(r.get("input_index", -1)) for r in progress] != list(range(len(progress))):
        raise ValueError("progress rows must be contiguous and ordered by input_index")

    reordered_results: list[dict[str, Any]] = []
    reordered_progress: list[dict[str, Any]] = []
    started = time.perf_counter()
    for input_index, record in enumerate(progress):
        group = results[input_index * budget:(input_index + 1) * budget]
        ranked = record.get("ranked_candidates", [])
        if len(group) != budget or len(ranked) != budget:
            raise ValueError(f"candidate budget mismatch at input {input_index}")
        if [row.get("smiles") for row in group] != [row.get("smiles") for row in ranked]:
            raise ValueError(f"candidate order mismatch at input {input_index}")
        scores = score_group(group, weights)
        # Keep invalid/empty rows at the tail so a high numeric fallback score
        # can never displace a chemically accepted candidate.
        order = sorted(range(budget), key=lambda j: (not bool(group[j].get("smiles")), -scores[j], j))
        new_group = []
        new_ranked = []
        for new_rank, old_rank in enumerate(order):
            new_group.append({**group[old_rank], "original_candidate_rank": old_rank,
                              "candidate_index": new_rank,
                              "reranker_score": scores[old_rank]})
            new_ranked.append({**ranked[old_rank], "original_candidate_rank": old_rank,
                               "reranker_score": scores[old_rank]})
        reordered_results.extend(new_group)
        reordered_progress.append({**record, "ranked_candidates": new_ranked})
    elapsed = time.perf_counter() - started

    args.output.parent.mkdir(parents=True, exist_ok=True)
    payload = {**source, "ranking": {"type": "static_validation_weighted",
                                      "weights": weights,
                                      "seconds": elapsed},
               "results": reordered_results}
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    Path(str(args.output) + ".progress.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in reordered_progress),
        encoding="utf-8")
    print(json.dumps({"output": str(args.output), "spectra": len(progress),
                      "candidate_budget": budget, "weights": weights,
                      "ranking_seconds": elapsed}, ensure_ascii=False))


if __name__ == "__main__":
    main()
