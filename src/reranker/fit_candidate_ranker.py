"""Fit a candidate ranker on train spectra and audit grouped out-of-fold ranks."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold


def read_examples(path: Path) -> dict:
    rows = [json.loads(line) for line in path.open(encoding="utf-8")]
    if not rows:
        raise ValueError("empty ranking examples")
    width = len(rows[0]["features"])
    if any(len(row["features"]) != width for row in rows):
        raise ValueError("feature width differs")
    feature_names = json.loads(path.with_suffix(".summary.json").read_text())["feature_names"]
    if len(feature_names) != width or "standardized_fit_score" not in feature_names:
        raise ValueError("feature metadata differs")
    return {
        "feature_names": feature_names,
        "x": np.asarray([row["features"] for row in rows], dtype=np.float32),
        "y": np.asarray([row["label"] for row in rows], dtype=np.uint8),
        "spectrum": np.asarray([row["input_index"] for row in rows], dtype=np.int32),
        "rank": np.asarray([row["original_rank"] for row in rows], dtype=np.int32),
        "reference_key": np.asarray([row["reference_key"] for row in rows]),
    }


def z_by_spectrum(values: np.ndarray, spectrum: np.ndarray) -> np.ndarray:
    output = np.empty_like(values, dtype=np.float64)
    for index in np.unique(spectrum):
        group = spectrum == index
        x = values[group]
        output[group] = (x - x.mean()) / max(float(x.std()), 1e-6)
    return output


def rank_hits(y: np.ndarray, spectrum: np.ndarray, rank: np.ndarray,
              score: np.ndarray) -> dict:
    hits = np.zeros(4, dtype=np.int64)
    for index in np.unique(spectrum):
        group = np.flatnonzero(spectrum == index)
        order = group[np.lexsort((rank[group], -score[group]))]
        positives = y[order].astype(bool)
        hits += [positives[:1].any(), positives[:5].any(),
                 positives[:10].any(), positives.any()]
    return {"spectra": int(len(np.unique(spectrum))), "hits_top1_top5_top10_pool": hits.tolist()}


def make_model() -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        max_iter=100, max_leaf_nodes=7, max_depth=3,
        min_samples_leaf=30, l2_regularization=5.0,
        learning_rate=0.05, class_weight="balanced", random_state=42,
    )


def select_features(data: dict, dropped: list[str]) -> dict:
    missing = sorted(set(dropped) - set(data["feature_names"]))
    if missing:
        raise ValueError(f"unknown dropped features: {missing}")
    keep = [i for i, name in enumerate(data["feature_names"]) if name not in dropped]
    names = [data["feature_names"][i] for i in keep]
    if "standardized_fit_score" not in names:
        raise ValueError("standardized_fit_score is required for the fit-score blend")
    return {**data, "x": data["x"][:, keep], "feature_names": names}


def evaluate_alphas(data: dict, predictions: np.ndarray) -> dict[str, dict]:
    fit_score = z_by_spectrum(data["x"][:, data["feature_names"].index("standardized_fit_score")], data["spectrum"])
    ranker_score = z_by_spectrum(predictions, data["spectrum"])
    return {str(alpha): rank_hits(data["y"], data["spectrum"], data["rank"],
                              alpha * ranker_score + (1 - alpha) * fit_score)
            for alpha in (0.0, 0.25, 0.5, 0.75, 1.0)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--validation", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--drop-features", nargs="*", default=[],
                        help="Feature ablation: drop named features from fitting and scoring")
    args = parser.parse_args()
    train = select_features(read_examples(args.train), args.drop_features)
    if train["y"].sum() < 20:
        raise ValueError("fewer than 20 positive training candidates")
    groups = train["reference_key"]
    folds = GroupKFold(n_splits=5)
    oof = np.empty(len(train["y"]), dtype=np.float64)
    for fit, held in folds.split(train["x"], train["y"], groups):
        model = make_model()
        model.fit(train["x"][fit], train["y"][fit])
        oof[held] = model.predict_proba(train["x"][held])[:, 1]
    oof_metrics = evaluate_alphas(train, oof)
    selected = max(oof_metrics, key=lambda alpha: (
        *oof_metrics[alpha]["hits_top1_top5_top10_pool"][:3], -float(alpha),
    ))
    model = make_model()
    model.fit(train["x"], train["y"])
    result = {
        "protocol": "Only one-third train candidate labels fit the model; five group folds by reference full InChIKey select the blend. Candidate feature extraction excludes reference except for labels and grouping. Validation, if supplied, is evaluated once without retuning.",
        "train_examples": int(len(train["y"])), "train_positive_candidates": int(train["y"].sum()),
        "train_spectra": int(len(np.unique(train["spectrum"]))),
        "oof": oof_metrics, "selected_alpha": float(selected),
        "feature_names": train["feature_names"], "dropped_features": args.drop_features,
    }
    if args.validation:
        validation = select_features(read_examples(args.validation), args.drop_features)
        if validation["feature_names"] != train["feature_names"]:
            raise ValueError("train/validation feature names differ")
        predicted = model.predict_proba(validation["x"])[:, 1]
        result["validation"] = evaluate_alphas(validation, predicted)
        result["validation_selected"] = result["validation"][selected]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, args.output_dir / "ranker.joblib")
    (args.output_dir / "summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
