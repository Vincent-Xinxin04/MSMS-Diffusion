"""Fit bond type on aligned generated states and audit a frozen presence gate."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from src.audit_bond_error_structural_gate import rank_within_spectrum


def load(root: Path, split: str) -> dict:
    shards = [np.load(root / split / f"shard{i}.npz") for i in range(4)]
    names = shards[0]["feature_names"].tolist()
    if any(shard["feature_names"].tolist() != names for shard in shards):
        raise ValueError("feature names differ")
    data = {key: np.concatenate([shard[key] for shard in shards]) for key in (
        "features", "labels", "class_labels", "spectrum_indices", "steps",
    )}
    data["feature_names"] = names
    return data


def selected_gate(data: dict, presence_model, threshold: float, limit: int) -> np.ndarray:
    scores = presence_model.predict_proba(data["features"])[:, 1]
    rank = rank_within_spectrum(scores, data["spectrum_indices"])
    return (scores >= threshold) & (rank < limit)


def evaluate(data: dict, selected: np.ndarray, class_model) -> dict:
    x = data["features"][selected]
    truth = data["class_labels"][selected]
    if not len(truth):
        raise ValueError("no selected candidates")
    predicted = class_model.predict(x)
    base_class = 1 + x[:, 2:6].argmax(-1)
    fragment_class = 1 + x[:, 7:11].argmax(-1)
    agreement = base_class == fragment_class
    correct = lambda candidate: int((candidate == truth).sum())
    return {
        "accepted": len(truth), "true_bonds": int((truth != 0).sum()),
        "class_model_exact": correct(predicted),
        "base_exact": correct(base_class),
        "fragment_exact": correct(fragment_class),
        "agreement_accepted": int(agreement.sum()),
        "agreement_exact": int(((base_class == truth) & agreement).sum()),
        "true_class_counts": {str(c): int((truth == c).sum()) for c in range(5)},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--presence-model", type=Path, required=True)
    parser.add_argument("--fit-spectra", type=int, default=800)
    parser.add_argument("--presence-threshold", type=float, default=0.5)
    parser.add_argument("--per-spectrum-limit", type=int, default=5)
    args = parser.parse_args()
    train = load(args.root, "train")
    validation = load(args.root, "validation")
    if train["feature_names"] != validation["feature_names"]:
        raise ValueError("train/validation features differ")
    fit = (train["spectrum_indices"] < args.fit_spectra) & (train["class_labels"] != 0)
    model = HistGradientBoostingClassifier(
        max_iter=150, max_leaf_nodes=15, max_depth=5,
        min_samples_leaf=30, l2_regularization=5.0,
        learning_rate=0.05, random_state=42,
    )
    model.fit(train["features"][fit], train["class_labels"][fit])
    presence_model = joblib.load(args.presence_model)
    calibration = {key: value[train["spectrum_indices"] >= args.fit_spectra]
                   if isinstance(value, np.ndarray) else value for key, value in train.items()}
    result = {
        "protocol": "Type classifier fits aligned true bonds only on first 800 one-third train spectra. Presence gate fixed at score>=0.5 and top five per spectrum from prior calibration. Compare class accuracy on remaining 200 train spectra and independent 200 validation spectra; reference alignment is diagnostic and may be optimistic.",
        "fit_positive_pairs": int(fit.sum()),
        "fit_class_counts": {str(c): int((train["class_labels"][fit] == c).sum()) for c in range(1, 5)},
        "calibration": evaluate(calibration, selected_gate(calibration, presence_model,
            args.presence_threshold, args.per_spectrum_limit), model),
        "validation": evaluate(validation, selected_gate(validation, presence_model,
            args.presence_threshold, args.per_spectrum_limit), model),
    }
    joblib.dump(model, args.root / "bond_class_model.joblib")
    (args.root / "bond_class_summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
