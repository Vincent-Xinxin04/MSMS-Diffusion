"""Fit a frozen-feature missed-bond classifier and test precision out of split."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score


def load_split(root: Path, split: str) -> dict[str, np.ndarray]:
    shards = [np.load(root / split / f"shard{i}.npz") for i in range(4)]
    names = shards[0]["feature_names"].tolist()
    if any(shard["feature_names"].tolist() != names for shard in shards):
        raise ValueError("feature names differ across shards")
    result = {key: np.concatenate([shard[key] for shard in shards]) for key in (
        "features", "labels", "spectrum_indices", "steps",
    )}
    result["feature_names"] = names
    if not np.isfinite(result["features"]).all():
        raise ValueError("nonfinite feature")
    return result


def evaluate(y: np.ndarray, p: np.ndarray, steps: np.ndarray, threshold: float) -> dict:
    result = {}
    for step in sorted(np.unique(steps), reverse=True):
        selected = steps == step
        truth = y[selected].astype(bool)
        scores = p[selected]
        accepted = scores >= threshold
        tp = int((accepted & truth).sum())
        fp = int((accepted & ~truth).sum())
        result[str(step)] = {
            "pairs": int(len(truth)), "missed_bonds": int(truth.sum()),
            "average_precision": float(average_precision_score(truth, scores)),
            "roc_auc": float(roc_auc_score(truth, scores)),
            "accepted": int(accepted.sum()), "correct": tp, "false_bonds": fp,
            "precision": tp / max(tp + fp, 1),
            "recall": tp / max(int(truth.sum()), 1),
            "max_probability": float(scores.max()),
        }
    return result


def choose_threshold(y: np.ndarray, p: np.ndarray, target_precision: float, min_correct: int) -> float:
    order = np.argsort(-p, kind="mergesort")
    labels = y[order].astype(np.int64)
    true_positive = np.cumsum(labels)
    count = np.arange(1, len(labels) + 1)
    valid = (true_positive >= min_correct) & (true_positive / count >= target_precision)
    if not valid.any():
        return float("inf")
    best = int(np.flatnonzero(valid)[-1])
    return float(np.nextafter(p[order[best]], -np.inf))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--fit-spectra", type=int, default=800)
    parser.add_argument("--target-precision", type=float, default=0.6)
    parser.add_argument("--min-calibration-correct", type=int, default=20)
    args = parser.parse_args()
    train = load_split(args.root, "train")
    validation = load_split(args.root, "validation")
    if train["feature_names"] != validation["feature_names"]:
        raise ValueError("train/validation feature names differ")
    fit = train["spectrum_indices"] < args.fit_spectra
    calibrate = ~fit
    if not fit.any() or not calibrate.any():
        raise ValueError("fit and calibration spectra are required")
    model = HistGradientBoostingClassifier(
        max_iter=100, max_leaf_nodes=15, max_depth=5,
        min_samples_leaf=100, l2_regularization=10.0,
        learning_rate=0.08, random_state=42,
    )
    model.fit(train["features"][fit], train["labels"][fit])
    calibration_prob = model.predict_proba(train["features"][calibrate])[:, 1]
    threshold = choose_threshold(
        train["labels"][calibrate], calibration_prob,
        args.target_precision, args.min_calibration_correct,
    )
    validation_prob = model.predict_proba(validation["features"])[:, 1]
    summary = {
        "protocol": "Source model frozen; fit on first 800 of 1000 one-third train spectra, choose threshold on remaining 200, evaluate once on separate validation spectra. State distribution is determined by the input feature exporter.",
        "feature_names": train["feature_names"],
        "fit_pairs": int(fit.sum()), "fit_missed_bonds": int(train["labels"][fit].sum()),
        "calibration_pairs": int(calibrate.sum()),
        "calibration_missed_bonds": int(train["labels"][calibrate].sum()),
        "target_precision": args.target_precision,
        "minimum_calibration_correct": args.min_calibration_correct,
        "selected_threshold": threshold if np.isfinite(threshold) else None,
        "calibration": evaluate(train["labels"][calibrate], calibration_prob, train["steps"][calibrate], threshold),
        "validation": evaluate(validation["labels"], validation_prob, validation["steps"], threshold),
    }
    args.root.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, args.root / "classifier.joblib")
    (args.root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"threshold": summary["selected_threshold"], "calibration": summary["calibration"], "validation": summary["validation"]}))


if __name__ == "__main__":
    main()
