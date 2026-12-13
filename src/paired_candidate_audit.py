"""Audit two completed sampling outputs on identical spectra and ranks."""
from __future__ import annotations

import argparse
import hashlib
import json
from functools import lru_cache
from pathlib import Path

from src.metrics.molecular_metrics import smiles_inchikey


@lru_cache(maxsize=100_000)
def _key(smiles: str | None) -> str | None:
    return smiles_inchikey(smiles)


def _read(path: Path) -> tuple[dict, list[dict]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    progress = Path(str(path) + ".progress.jsonl")
    with progress.open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    indices = [row["input_index"] for row in rows]
    if indices != list(range(len(rows))):
        raise ValueError(f"Progress indices are not contiguous and ordered: {progress}")
    if payload["metrics"]["spectrum_count"] != len(rows):
        raise ValueError(f"Summary and progress disagree: {path}")
    return payload, rows


def _hit_flags(row: dict, ranks: tuple[int, ...]) -> dict[int, bool]:
    truth = _key(row["reference"])
    if truth is None:
        raise ValueError(f"Missing or invalid reference at input {row['input_index']}")
    candidates = row["ranked_candidates"]
    return {rank: any(_key(item.get("smiles")) == truth for item in candidates[:rank])
            for rank in ranks}


def audit(control_path: Path, treatment_path: Path,
          historical_reference_path: Path | None = None) -> dict:
    control, left = _read(control_path)
    treatment, right = _read(treatment_path)
    if len(left) != len(right):
        raise ValueError("Arms contain different numbers of spectra")
    for field in ("seed", "condition_encoding_mode"):
        if control.get(field) != treatment.get(field):
            raise ValueError(f"Arms use different {field}: {control.get(field)} != {treatment.get(field)}")
    budget = int(control["metrics"]["samples_per_input"])
    if budget != int(treatment["metrics"]["samples_per_input"]) or budget < 10:
        raise ValueError("Arms must share a candidate budget of at least 10")
    control_protocol = control.get("sampling_protocol")
    treatment_protocol = treatment.get("sampling_protocol")
    if control_protocol is not None and treatment_protocol is not None:
        for field in (
            "seed", "samples_per_input", "final_step_attempts",
            "require_connected", "formula_guided_edge_repair",
            "bond_presence_logit_bias", "condition_encoding_mode",
        ):
            if control_protocol.get(field) != treatment_protocol.get(field):
                raise ValueError(
                    f"Arms use different {field}: "
                    f"{control_protocol.get(field)} != {treatment_protocol.get(field)}"
                )
    ranks = (1, 5, 10, budget)
    flags = {"control": [], "treatment": []}
    for index, (a, b) in enumerate(zip(left, right)):
        if (a["input_index"], a["formula"], a["reference"]) != (
                b["input_index"], b["formula"], b["reference"]):
            raise ValueError(f"Input, formula, or reference mismatch at index {index}")
        for row in (a, b):
            if len(row["ranked_candidates"]) != budget or len(row["sampled_candidates"]) != budget:
                raise ValueError(f"Candidate budget mismatch at index {index}")
        flags["control"].append(_hit_flags(a, ranks))
        flags["treatment"].append(_hit_flags(b, ranks))
    exact = {}
    for rank in ranks:
        a_hits = {i for i, hit in enumerate(flags["control"]) if hit[rank]}
        b_hits = {i for i, hit in enumerate(flags["treatment"]) if hit[rank]}
        exact[f"top{rank}"] = {
            "control_hits": len(a_hits), "treatment_hits": len(b_hits),
            "gained_indices": sorted(b_hits - a_hits),
            "lost_indices": sorted(a_hits - b_hits),
        }
        if rank <= 10:
            metric = f"Accuracy@{rank}"
            for name, hits, payload in (("control", a_hits, control),
                                        ("treatment", b_hits, treatment)):
                observed = payload["metrics"].get(metric)
                if observed is None or abs(observed - len(hits) / len(left)) > 1e-9:
                    raise ValueError(f"{name} {metric} does not match saved candidates")
    left_metrics, right_metrics = control["metrics"], treatment["metrics"]
    metrics = {}
    for name in sorted(left_metrics.keys() | right_metrics.keys()):
        a, b = left_metrics.get(name), right_metrics.get(name)
        difference = (b - a if isinstance(a, (int, float)) and not isinstance(a, bool)
                      and isinstance(b, (int, float)) and not isinstance(b, bool) else None)
        metrics[name] = {"control": a, "treatment": b, "difference": difference}
    sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    report = {
        "protocol": "same ordered spectra, full InChIKey, original candidate ranks; invalid candidates remain failures",
        "spectra": len(left), "candidate_budget": budget,
        "control": {"path": str(control_path), "sha256": sha(control_path)},
        "treatment": {"path": str(treatment_path), "sha256": sha(treatment_path)},
        "exact": exact, "metrics": metrics,
    }
    if historical_reference_path is not None:
        historical_payload = json.loads(
            historical_reference_path.read_text(encoding="utf-8")
        )
        historical = historical_payload[
            "post_training_evaluation_dispatch"
        ]["saved_base36_reference"]
        historical_hits = historical["hits"]
        live_base36_metrics = control["metrics"]
        report["historical_base36_reference"] = {
            "path": str(historical_reference_path),
            "sha256": sha(historical_reference_path),
            "spectra": int(historical["test_samples"]),
            "candidate_budget": int(historical["candidates_per_spectrum"]),
            "hits": historical_hits,
            "accuracy": historical["accuracy"],
            "live_base36_delta_vs_history": {
                f"top{k}": {
                    "live_hits": exact[f"top{k}"]["control_hits"],
                    "historical_hits": int(historical_hits[f"top{k}"]),
                    "hit_delta": (
                        exact[f"top{k}"]["control_hits"]
                        - int(historical_hits[f"top{k}"])
                    ),
                    "live_accuracy": live_base36_metrics.get(f"Accuracy@{k}"),
                    "historical_accuracy": historical["accuracy"][f"top{k}"],
                }
                for k in (1, 5, 10)
            },
            "note": "A nonzero live-vs-history delta means the regenerated Base36 control did not reproduce the recorded candidate ranking exactly.",
        }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control", type=Path, required=True)
    parser.add_argument("--treatment", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--historical-reference", type=Path, default=None)
    args = parser.parse_args()
    report = audit(args.control, args.treatment, args.historical_reference)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"spectra": report["spectra"], "exact": report["exact"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
