"""Select a time-specific add-bond gate on train calibration and audit validation."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np


def load(root: Path, split: str, model, fit_spectra: int) -> dict:
    shards = [np.load(root / split / f"shard{i}.npz") for i in range(4)]
    names = shards[0]["feature_names"].tolist()
    x = np.concatenate([shard["features"] for shard in shards])
    y = np.concatenate([shard["labels"] for shard in shards]).astype(bool)
    spectrum = np.concatenate([shard["spectrum_indices"] for shard in shards])
    step = np.concatenate([shard["steps"] for shard in shards])
    take = spectrum >= fit_spectra if split == "train" else np.ones(len(y), dtype=bool)
    x, y, spectrum, step = x[take], y[take], spectrum[take], step[take]
    return {"x": x, "y": y, "spectrum": spectrum, "step": step,
            "score": model.predict_proba(x)[:, 1], "names": names}


def rank_within_spectrum(scores: np.ndarray, spectrum: np.ndarray) -> np.ndarray:
    order = np.lexsort((-scores, spectrum))
    sorted_spectrum = spectrum[order]
    starts = np.maximum.accumulate(np.where(
        np.r_[True, sorted_spectrum[1:] != sorted_spectrum[:-1]],
        np.arange(len(order)), 0,
    ))
    rank = np.empty(len(order), dtype=np.int32)
    rank[order] = np.arange(len(order)) - starts
    return rank


def stats(y: np.ndarray, mask: np.ndarray) -> dict:
    correct = int((mask & y).sum())
    accepted = int(mask.sum())
    return {"accepted": accepted, "correct": correct, "false_bonds": accepted - correct,
            "precision": correct / max(accepted, 1), "net_fixed_minus_harmed": 2 * correct - accepted}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--fit-spectra", type=int, default=800)
    args = parser.parse_args()
    model = joblib.load(args.root / "classifier.joblib")
    calibration = load(args.root, "train", model, args.fit_spectra)
    validation = load(args.root, "validation", model, args.fit_spectra)
    if calibration["names"] != validation["names"]:
        raise ValueError("feature names differ")
    names = calibration["names"]
    remaining_i = names.index("base_remaining_valence_i")
    remaining_j = names.index("base_remaining_valence_j")
    result = {"protocol": "Rule selected solely on held-out train spectra 800-999; independent one-third validation labels used only for final audit. Frozen source model and teacher-forced graphs.", "rules": {}}
    for step in (300, 100, 20):
        candidates = []
        c = calibration
        in_step = c["step"] == step
        x, y, score, spectrum = (c[key][in_step] for key in ("x", "y", "score", "spectrum"))
        rank = rank_within_spectrum(score, spectrum)
        for threshold in (0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50):
            for minimum_remaining in (float("-inf"), 0.0, 0.25, 0.5, 1.0):
                valence_ok = (x[:, remaining_i] >= minimum_remaining) & (x[:, remaining_j] >= minimum_remaining)
                for per_spectrum_limit in (1, 2, 3, 5):
                    mask = (score >= threshold) & valence_ok & (rank < per_spectrum_limit)
                    measured = stats(y, mask)
                    if measured["correct"] >= 20 and measured["precision"] >= 0.6:
                        candidates.append((measured["net_fixed_minus_harmed"], measured["correct"],
                                           threshold, minimum_remaining, per_spectrum_limit, measured))
        if not candidates:
            result["rules"][str(step)] = {"selected": None, "reason": "No calibration rule meets 20 correct at >=60% precision"}
            continue
        _, _, threshold, minimum_remaining, limit, measured = max(candidates)
        v = validation
        in_step = v["step"] == step
        x, y, score, spectrum = (v[key][in_step] for key in ("x", "y", "score", "spectrum"))
        rank = rank_within_spectrum(score, spectrum)
        mask = ((score >= threshold) & (x[:, remaining_i] >= minimum_remaining)
                & (x[:, remaining_j] >= minimum_remaining) & (rank < limit))
        result["rules"][str(step)] = {
            "selected": {"score_threshold": threshold, "minimum_remaining_valence": minimum_remaining if np.isfinite(minimum_remaining) else None, "per_spectrum_limit": limit},
            "calibration": measured, "validation": stats(y, mask),
        }
    output = args.root / "structural_gate_summary.json"
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result["rules"]))


if __name__ == "__main__":
    main()
