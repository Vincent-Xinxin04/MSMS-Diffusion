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
    "neg_attempts": 0.0,
    "neg_edits": 0.0,
}


def _finite(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _percentiles(values: list[float | None]) -> np.ndarray:
    """Within-spectrum midrank percentile scores, giving tied values identical ranks."""
    valid = [(i, v) for i, v in enumerate(values) if v is not None]
    result = np.full(len(values), 0.5, dtype=np.float64)
    if not valid:
        return result
    array = np.asarray([v for _, v in valid], dtype=np.float64)
    n = len(array)
    if n == 1:
        result[valid[0][0]] = 0.5
        return result
    order = np.argsort(array, kind="mergesort")
    sorted_vals = array[order]
    ranks = np.empty(n, dtype=np.float64)
    start = 0
    while start < n:
        end = start + 1
        while end < n and sorted_vals[end] == sorted_vals[start]:
            end += 1
        avg_rank = 0.5 * (start + end - 1) / (n - 1)
        ranks[order[start:end]] = avg_rank
        start = end
    for (index, _), rank in zip(valid, ranks):
        result[index] = rank
    return result


def score_group(
    candidates: list[dict[str, Any]],
    weights: dict[str, float],
    sampled_candidates: list[dict[str, Any]] | None = None,
) -> list[float]:
    """Score one spectrum's candidate rows using only inference-time fields.

    ``candidates`` should be the rich per-spectrum ``ranked_candidates`` rows from
    ``.progress.jsonl`` (which retain fragment/fit/frequency fields omitted from
    the compact ``results`` table). ``sampled_candidates`` provides repeated-draw
    statistics for ``fit_stability`` and fallback frequency counts.
    """
    smiles = [str(c.get("smiles") or "") for c in candidates]
    sampled = sampled_candidates or []

    # True draw frequency: prefer explicit candidate_frequency saved by sample.py,
    # then count across repeated draws in sampled_candidates, and only fall back
    # to counting candidates when neither source is available.
    sampled_counts = Counter(
        str(c.get("accepted_smiles") or c.get("smiles") or "")
        for c in sampled
        if (c.get("accepted_smiles") or c.get("smiles"))
    )
    fallback_counts = Counter(s for s in smiles if s)
    freq_values: list[float | None] = []
    for c, s in zip(candidates, smiles):
        if not s:
            freq_values.append(None)
            continue
        explicit_freq = _finite(c.get("candidate_frequency"))
        if explicit_freq is not None:
            freq_values.append(explicit_freq)
        elif sampled_counts:
            freq_values.append(float(sampled_counts.get(s, 0)))
        else:
            freq_values.append(float(fallback_counts.get(s, 0)))

    # Fit stability (mean - std of raw_fit_score across repeated draws of the same SMILES)
    fit_groups: dict[str, list[float]] = {}
    source_draws = sampled if sampled else candidates
    for c in source_draws:
        s = str(c.get("accepted_smiles") or c.get("smiles") or "")
        v = _finite(c.get("raw_fit_score"))
        if s and v is not None:
            fit_groups.setdefault(s, []).append(v)
    stability: list[float | None] = []
    for s in smiles:
        vals = fit_groups.get(s)
        if s and vals:
            stability.append(float(np.mean(vals) - np.std(vals)))
        else:
            stability.append(None)

    base = [_finite(c.get("ranking_score")) for c in candidates]
    neg_attempts = [
        (-v if (v := _finite(c.get("final_step_attempts_used"))) is not None else None)
        for c in candidates
    ]
    neg_edits = [
        (-v if (v := _finite(c.get("formula_guided_edge_edits_tested"))) is not None else None)
        for c in candidates
    ]
    features = {
        "base": _percentiles(base),
        "fragment_mean": _percentiles([_finite(c.get("fragment_support_mean")) for c in candidates]),
        "fragment_coverage": _percentiles([_finite(c.get("fragment_support_coverage")) for c in candidates]),
        "fragment_bond_logp": _percentiles([_finite(c.get("fragment_bond_type_logp")) for c in candidates]),
        "frequency": _percentiles(freq_values),
        "fit_stability": _percentiles(stability),
        "neg_attempts": _percentiles(neg_attempts),
        "neg_edits": _percentiles(neg_edits),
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
        # Merge compact results row with rich ranked_candidates row so fragment,
        # frequency, and fit fields are always populated.
        merged_candidates = [{**g_row, **r_row} for g_row, r_row in zip(group, ranked)]
        scores = score_group(
            merged_candidates,
            weights,
            sampled_candidates=record.get("sampled_candidates"),
        )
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
