"""Apply a fixed train-selected ranker to saved candidates without regeneration."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np

from src.reranker.fit_candidate_ranker import z_by_spectrum


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-output", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--ranker-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source = json.loads(args.source_output.read_text(encoding="utf-8"))
    budget = int(source.get("metrics", {}).get("samples_per_input", 0))
    if budget < 10 or len(source["results"]) % budget:
        raise ValueError("invalid source candidate budget")
    spectrum_count = len(source["results"]) // budget
    feature_rows = [json.loads(line) for line in args.features.open(encoding="utf-8")]
    all_x = np.asarray([row["features"] for row in feature_rows], dtype=np.float32)
    spectrum = np.asarray([row["input_index"] for row in feature_rows], dtype=np.int32)
    rank = np.asarray([row["original_rank"] for row in feature_rows], dtype=np.int32)
    ranker_summary = json.loads((args.ranker_dir / "summary.json").read_text())
    feature_summary = json.loads(args.features.with_suffix(".summary.json").read_text())
    feature_names = feature_summary["feature_names"]
    if all_x.shape[1] != len(feature_names):
        raise ValueError("candidate feature width differs from its metadata")
    if any(name not in feature_names for name in ranker_summary["feature_names"]):
        raise ValueError("ranker and candidate feature names differ")
    selected_columns = [feature_names.index(name) for name in ranker_summary["feature_names"]]
    x = all_x[:, selected_columns]
    feature_names = ranker_summary["feature_names"]
    selected_alpha = float(ranker_summary["selected_alpha"])
    if not 0 <= selected_alpha <= 1:
        raise ValueError("ranker blend is outside [0, 1]")
    model = joblib.load(args.ranker_dir / "ranker.joblib")
    started = time.perf_counter()
    prediction = model.predict_proba(x)[:, 1]
    score = (selected_alpha * z_by_spectrum(prediction, spectrum)
             + (1 - selected_alpha) * z_by_spectrum(
                 x[:, feature_names.index("standardized_fit_score")], spectrum))
    extraction_seconds = float(feature_summary["feature_extraction_seconds"])
    if int(feature_summary["spectra"]) != spectrum_count:
        raise ValueError("feature and source spectrum counts differ")
    progress_source = Path(str(args.source_output) + ".progress.jsonl")
    progress_rows = [json.loads(line) for line in progress_source.open(encoding="utf-8")]
    if len(progress_rows) != spectrum_count:
        raise ValueError("progress and source spectrum counts differ")
    results = []
    orders = {}
    for input_index in range(spectrum_count):
        group = source["results"][input_index * budget:(input_index + 1) * budget]
        positions = np.flatnonzero(spectrum == input_index)
        if any(int(item.get("input_index", -1)) != input_index or
               int(item.get("candidate_index", -1)) != j
               for j, item in enumerate(group)):
            raise ValueError("source output order mismatch")
        if len(positions) != sum(bool(item.get("smiles")) for item in group):
            raise ValueError("valid candidate count differs")
        for position in positions:
            original_rank = int(rank[position])
            if original_rank >= budget or group[original_rank].get("smiles") != feature_rows[position]["smiles"]:
                raise ValueError("candidate identity differs from feature export")
        order = positions[np.lexsort((rank[positions], -score[positions]))]
        selected_ranks = [int(rank[position]) for position in order]
        orders[input_index] = selected_ranks
        reordered = [group[j] for j in selected_ranks]
        reordered += [item for item in group if not item.get("smiles")]
        if len(reordered) != budget:
            raise ValueError("reranking changed candidate budget")
        score_by_rank = {int(rank[position]): float(score[position]) for position in positions}
        for new_rank, item in enumerate(reordered):
            previous_rank = int(item["candidate_index"])
            results.append({**item, "candidate_index": new_rank,
                            "original_candidate_rank": previous_rank,
                            "previous_ranking_score": item.get("ranking_score"),
                            "ranking_score": score_by_rank.get(previous_rank)})
    ranker_seconds = time.perf_counter() - started
    overhead_per_spectrum = (extraction_seconds + ranker_seconds) / spectrum_count
    args.output.parent.mkdir(parents=True, exist_ok=True)
    output = {
        "experiment": source.get("experiment"), "task": source.get("task"),
        "ablation_mode": source.get("ablation_mode"), "seed": source.get("seed"),
        "ranking": {"source_output": str(args.source_output), "ranker_dir": str(args.ranker_dir),
                    "selected_alpha": selected_alpha, "feature_extraction_seconds": extraction_seconds,
                    "ranker_seconds": ranker_seconds},
        "results": results,
        # Preserve sampling-only diagnostics; evaluate_ranked_output replaces
        # rank-dependent metrics after the new order has been applied.
        "metrics": source.get("metrics", {"samples_per_input": budget}),
    }
    args.output.write_text(json.dumps(output, ensure_ascii=False) + "\n", encoding="utf-8")
    with Path(str(args.output) + ".progress.jsonl").open("w", encoding="utf-8") as stream:
        for record in progress_rows:
            input_index = int(record["input_index"])
            ranked = record["ranked_candidates"]
            selected_ranks = orders[input_index]
            record["ranked_candidates"] = ([ranked[j] for j in selected_ranks]
                                           + [item for item in ranked if not item.get("smiles")])
            record["sample_inference_seconds"] += overhead_per_spectrum
            record["ranking_overhead_seconds"] = overhead_per_spectrum
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(json.dumps({"output": str(args.output), "spectra": spectrum_count,
                      "budget": budget, "alpha": selected_alpha,
                      "ranking_overhead_seconds_per_spectrum": overhead_per_spectrum}))


if __name__ == "__main__":
    main()
