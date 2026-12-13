"""Compare one fragment test result with the saved Base36 and FRIGID references."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def _read_metrics(path: Path) -> tuple[dict, dict]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, list):
        if len(payload) != 1 or not isinstance(payload[0], dict):
            raise ValueError(f"Expected one baseline metrics row in {path}")
        row = payload[0]
        return row, row
    if not isinstance(payload, dict):
        raise ValueError(f"Unexpected metrics payload in {path}")
    metrics = payload.get("metrics", payload)
    if not isinstance(metrics, dict):
        raise ValueError(f"Missing metrics object in {path}")
    return payload, metrics


def _hits_from_accuracy(value, samples: int) -> int | None:
    return int(round(float(value) * samples)) if value is not None else None


def compare(candidate_path: Path, historical_base36_path: Path,
            frigid_path: Path) -> dict:
    candidate_payload, candidate = _read_metrics(candidate_path)
    history = json.loads(historical_base36_path.read_text(encoding="utf-8"))
    base36 = history["post_training_evaluation_dispatch"]["saved_base36_reference"]
    _, frigid = _read_metrics(frigid_path)

    samples = int(candidate.get("spectrum_count", candidate.get("reference_count", 0)))
    if samples != 885:
        raise ValueError(f"Expected the full 885-spectrum test split, got {samples}")
    if int(candidate.get("samples_per_input", 0)) != 100:
        raise ValueError("The stage-3 evaluation must contain 100 candidates per spectrum")

    scores = {}
    for k in (1, 5, 10):
        current_accuracy = candidate.get(f"Accuracy@{k}")
        current_hits = _hits_from_accuracy(current_accuracy, samples)
        history_hits = int(base36["hits"][f"top{k}"])
        history_accuracy = float(base36["accuracy"][f"top{k}"])
        frigid_accuracy = frigid.get(f"accuracy@{k}")
        frigid_hits = _hits_from_accuracy(frigid_accuracy, samples)
        scores[f"top{k}"] = {
            "stage3": {"hits": current_hits, "accuracy": current_accuracy},
            "base36_history": {
                "hits": history_hits, "accuracy": history_accuracy,
                "delta_hits": current_hits - history_hits if current_hits is not None else None,
            },
            "frigid_ft": {
                "hits": frigid_hits, "accuracy": frigid_accuracy,
                "delta_hits": current_hits - frigid_hits
                if current_hits is not None and frigid_hits is not None else None,
                "strictly_exceeded": current_hits > frigid_hits
                if current_hits is not None and frigid_hits is not None else None,
            },
        }

    oracle_hits = candidate.get("candidate_pool_oracle_hits")
    if oracle_hits is None:
        raise ValueError("Stage-3 metrics lack candidate_pool_oracle_hits")
    return {
        "protocol": {
            "spectra": samples,
            "candidate_budget": int(candidate["samples_per_input"]),
            "final_step_attempts": candidate.get("final_step_attempts_per_candidate"),
            "condition_encoding_mode": candidate_payload.get("condition_encoding_mode"),
            "require_connected": candidate_payload.get("sampling_protocol", {}).get("require_connected"),
            "formula_guided_edge_repair": candidate_payload.get("sampling_protocol", {}).get("formula_guided_edge_repair"),
            "bond_presence_logit_bias": candidate_payload.get("sampling_protocol", {}).get("bond_presence_logit_bias"),
            "mces": candidate.get("MCES evaluation", "not recorded"),
        },
        "stage3_candidate_pool": {
            "exact_oracle_hits": int(oracle_hits),
            "accuracy": candidate.get("candidate_pool_oracle_accuracy"),
            "strict_hits_needed_to_exceed_frigid_top10": 120,
            "can_reranking_alone_exceed_frigid_top10": int(oracle_hits) >= 120,
        },
        "scores": scores,
        "other_stage3_metrics": candidate,
        "baseline_sources": {
            "base36_history": {
                "path": str(historical_base36_path),
                "sha256": hashlib.sha256(historical_base36_path.read_bytes()).hexdigest(),
                "hits": base36["hits"],
            },
            "frigid_ft": {
                "path": str(frigid_path),
                "sha256": hashlib.sha256(frigid_path.read_bytes()).hexdigest(),
                "samples": int(frigid.get("samples", 885)),
                "unsupported": int(frigid.get("status_counts", {}).get("unsupported_adduct", 0)),
                "note": "Unsupported spectra remain failures in the full 885-spectrum denominator.",
            },
        },
        "per_spectrum_paired_comparison": {
            "available": False,
            "reason": "The historical Base36 candidate output is not being regenerated; this report compares aggregate scores and pool oracle only.",
        },
        "interpretation": "Internal comparison only: this test set has been used during prior model development.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-json", type=Path, required=True)
    parser.add_argument("--historical-base36", type=Path, required=True)
    parser.add_argument("--frigid-json", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payload = compare(args.candidate_json, args.historical_base36, args.frigid_json)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "stage3": {key: value["stage3"]["hits"] for key, value in payload["scores"].items()},
        "frigid": {key: value["frigid_ft"]["hits"] for key, value in payload["scores"].items()},
        "candidate_pool_oracle_hits": payload["stage3_candidate_pool"]["exact_oracle_hits"],
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
