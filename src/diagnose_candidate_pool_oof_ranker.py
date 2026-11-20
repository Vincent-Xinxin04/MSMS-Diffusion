"""Out-of-fold learned reranker diagnostic for an existing 100-draw pool.

This script does not generate candidates. It reconstructs each original
validation spectrum's 100 draws from the five 20-draw chunks, keeps unique
valid/connected/formula-matched molecules, and compares frequency ranking with
a fixed logistic ranker under reference-InChIKey-grouped cross-validation.
The validation labels are used only for OOF analysis, never as model features.
"""
from __future__ import annotations

import argparse
import json
import math
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Crippen, Descriptors, Lipinski, rdMolDescriptors
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.metrics.molecular_metrics import molecule_inchikey


ELEMENTS = ("C", "H", "N", "O", "S", "P", "F", "Cl", "Br", "I")
FORMULA_RE = re.compile(r"([A-Z][a-z]?)(\d*)")
FOLD_COUNT = 5
BOOTSTRAP_REPLICATES = 10_000
BOOTSTRAP_SEED = 20261121


def load_order(path: Path) -> list[dict]:
    rows = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"Invalid or empty order file: {path}")
    return rows


def load_progress(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if int(row.get("input_index", -1)) != len(rows):
                raise ValueError(f"Non-contiguous input_index at {path}:{line_number}")
            rows.append(row)
    return rows


def parse_formula(formula: str) -> dict[str, int]:
    result = {element: 0 for element in ELEMENTS}
    position = 0
    for match in FORMULA_RE.finditer(formula):
        if match.start() != position:
            raise ValueError(f"Could not parse molecular formula: {formula}")
        element, count = match.groups()
        if element in result:
            result[element] = int(count or "1")
        position = match.end()
    if position != len(formula):
        raise ValueError(f"Could not parse molecular formula: {formula}")
    return result


def candidate_descriptors(mol: Chem.Mol) -> dict[str, float]:
    atoms = list(mol.GetAtoms())
    n_atoms = len(atoms)
    return {
        "mol_wt": float(Descriptors.MolWt(mol)),
        "logp": float(Crippen.MolLogP(mol)),
        "tpsa": float(rdMolDescriptors.CalcTPSA(mol)),
        "heavy_atoms": float(rdMolDescriptors.CalcNumHeavyAtoms(mol)),
        "bonds": float(mol.GetNumBonds()),
        "rings": float(rdMolDescriptors.CalcNumRings(mol)),
        "aromatic_rings": float(rdMolDescriptors.CalcNumAromaticRings(mol)),
        "aliphatic_rings": float(rdMolDescriptors.CalcNumAliphaticRings(mol)),
        "hbd": float(Lipinski.NumHDonors(mol)),
        "hba": float(Lipinski.NumHAcceptors(mol)),
        "rotatable_bonds": float(Lipinski.NumRotatableBonds(mol)),
        "formal_charge": float(Chem.GetFormalCharge(mol)),
        "aromatic_atom_fraction": sum(a.GetIsAromatic() for a in atoms) / max(n_atoms, 1),
        "hetero_atoms": float(sum(a.GetAtomicNum() not in (1, 6) for a in atoms)),
        "stereo_centers": float(rdMolDescriptors.CalcNumAtomStereoCenters(mol)),
    }


def chunk_score_percentiles(candidates: list[dict]) -> dict[int, float]:
    scored = []
    for position, candidate in enumerate(candidates):
        score = candidate.get("ranking_score")
        if score is not None and math.isfinite(float(score)):
            scored.append((position, float(score)))
    scored.sort(key=lambda pair: pair[1])
    result = {}
    index = 0
    while index < len(scored):
        stop = index + 1
        while stop < len(scored) and scored[stop][1] == scored[index][1]:
            stop += 1
        percentile = ((index + stop - 1) / 2) / max(len(scored) - 1, 1)
        for position, _ in scored[index:stop]:
            result[position] = percentile
        index = stop
    return result


def reconstruct(gpu_specs: list[tuple[list[dict], list[dict]]]) -> dict[int, dict]:
    spectra: dict[int, dict] = {}
    for progress_rows, order_rows in gpu_specs:
        if len(progress_rows) != len(order_rows) * 5:
            raise ValueError(
                f"Expected five 20-draw rows per spectrum; got {len(progress_rows)} "
                f"rows for {len(order_rows)} ordered spectra"
            )
        for row in progress_rows:
            expanded_index = int(row["input_index"])
            local_spectrum = expanded_index // 5
            chunk_index = expanded_index % 5
            if local_spectrum >= len(order_rows):
                raise ValueError(f"Expanded index out of range: {expanded_index}")
            order = order_rows[local_spectrum]
            validation_index = int(order["validation_index"])
            formula = str(row["formula"])
            reference = row.get("reference")
            if not reference or not row.get("sampled_candidates"):
                raise ValueError(f"Missing reference or candidates at {validation_index}")
            entry = spectra.setdefault(validation_index, {
                "formula": formula,
                "reference": reference,
                "reference_key": molecule_inchikey(Chem.MolFromSmiles(reference)),
                "draws": [],
                "by_key": {},
                "target_counts": parse_formula(formula),
            })
            if entry["formula"] != formula or entry["reference"] != reference:
                raise ValueError(f"Mismatched source spectrum across chunks: {validation_index}")

            candidates = row["sampled_candidates"]
            percentiles = chunk_score_percentiles(candidates)
            for candidate_position, candidate in enumerate(candidates):
                smiles = candidate.get("accepted_smiles")
                mol = Chem.MolFromSmiles(smiles) if smiles else None
                if mol is None or len(Chem.GetMolFrags(mol)) != 1:
                    continue
                if not bool(candidate.get("formula_match")):
                    continue
                key = molecule_inchikey(mol)
                if key is None:
                    continue
                draw_position = chunk_index * len(candidates) + candidate_position
                item = entry["by_key"].get(key)
                if item is None:
                    features = candidate_descriptors(mol)
                    target_counts = entry["target_counts"]
                    for element, count in target_counts.items():
                        features[f"target_{element}"] = float(count)
                    item = {
                        "key": key,
                        "smiles": Chem.MolToSmiles(mol, isomericSmiles=True),
                        "features": features,
                        "score_values": [],
                        "score_percentiles": [],
                        "chunk_ids": set(),
                        "first_draw": draw_position,
                        "label": int(key == entry["reference_key"]),
                    }
                    entry["by_key"][key] = item
                item["score_percentiles"].append(percentiles.get(candidate_position, 0.0))
                raw_score = candidate.get("ranking_score")
                if raw_score is not None and math.isfinite(float(raw_score)):
                    item["score_values"].append(float(raw_score))
                item["chunk_ids"].add(chunk_index)
                item["first_draw"] = min(item["first_draw"], draw_position)
                entry["draws"].append(key)

    if len(spectra) != 876:
        raise ValueError(f"Expected 876 original validation spectra, reconstructed {len(spectra)}")
    for index, spectrum in spectra.items():
        if len(spectrum["draws"]) == 0:
            # Keep the spectrum in the evaluation denominator; it contributes
            # a miss and zero similarity for every Top-k cutoff.
            continue
        if len(spectrum["draws"]) != 100:
            # The raw draw count is 100, but malformed/invalid/formula-mismatched
            # candidates are expected to be absent from the accepted pool.
            pass
        frequencies = defaultdict(int)
        for key in spectrum["draws"]:
            frequencies[key] += 1
        pool_size = len(spectrum["by_key"])
        for item in spectrum["by_key"].values():
            item["frequency"] = frequencies[item["key"]]
            item["features"].update({
                "log_frequency": math.log1p(item["frequency"]),
                "accepted_frequency_fraction": item["frequency"] / max(len(spectrum["draws"]), 1),
                "pool_size": float(pool_size),
                "score_percentile_mean": float(np.mean(item["score_percentiles"])),
                "score_percentile_max": float(np.max(item["score_percentiles"])),
                "score_percentile_std": float(np.std(item["score_percentiles"])),
                "chunk_coverage": float(len(item["chunk_ids"]) / 5),
                "first_draw_fraction": item["first_draw"] / 99.0,
            })
    return spectra


def evaluate_order(spectra: dict[int, dict], score_by_key: dict[int, dict[str, float]]) -> dict:
    from rdkit.Chem import rdFingerprintGenerator

    morgan = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    per_spectrum = {name: {f"Accuracy@{k}": [] for k in (1, 5, 10)} for name in score_by_key}
    for name in score_by_key:
        for k in (1, 5, 10):
            per_spectrum[name][f"Morgan Tanimoto@{k}"] = []
            per_spectrum[name][f"Tanimoto@{k}"] = []

    oracle = 0
    for index, spectrum in spectra.items():
        reference = Chem.MolFromSmiles(spectrum["reference"])
        reference_key = spectrum["reference_key"]
        reference_morgan = morgan.GetFingerprint(reference)
        reference_rdk = Chem.RDKFingerprint(reference)
        candidates = list(spectrum["by_key"].values())
        oracle += any(candidate["label"] for candidate in candidates)
        fingerprints = {}
        for candidate in candidates:
            mol = Chem.MolFromSmiles(candidate["smiles"])
            fingerprints[candidate["key"]] = (
                morgan.GetFingerprint(mol), Chem.RDKFingerprint(mol)
            )
        for name, scores in score_by_key.items():
            ranked = sorted(
                candidates,
                key=lambda candidate: (
                    scores[index].get(candidate["key"], float("-inf")),
                    candidate["frequency"],
                    -candidate["first_draw"],
                ),
                reverse=True,
            )
            exact = [candidate["key"] == reference_key for candidate in ranked]
            for k in (1, 5, 10):
                top = ranked[:k]
                per_spectrum[name][f"Accuracy@{k}"].append(float(any(exact[:k])))
                per_spectrum[name][f"Morgan Tanimoto@{k}"].append(max(
                    DataStructs.TanimotoSimilarity(fingerprints[item["key"]][0], reference_morgan)
                    for item in top
                ) if top else 0.0)
                per_spectrum[name][f"Tanimoto@{k}"].append(max(
                    DataStructs.TanimotoSimilarity(fingerprints[item["key"]][1], reference_rdk)
                    for item in top
                ) if top else 0.0)
    result = {"candidate_pool_oracle_spectra": int(oracle)}
    for name, metric_map in per_spectrum.items():
        result[name] = {metric: float(np.mean(values)) for metric, values in metric_map.items()}
    return result, per_spectrum


def paired_bootstrap(base: list[float], other: list[float], seed: int) -> dict:
    differences = np.asarray(other, dtype=float) - np.asarray(base, dtype=float)
    rng = np.random.default_rng(seed)
    samples = rng.integers(0, len(differences), size=(BOOTSTRAP_REPLICATES, len(differences)))
    means = differences[samples].mean(axis=1)
    return {
        "delta": float(differences.mean()),
        "ci95": [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu3-progress", type=Path, required=True)
    parser.add_argument("--gpu4-progress", type=Path, required=True)
    parser.add_argument("--order-gpu3", type=Path, required=True)
    parser.add_argument("--order-gpu4", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    RDLogger.DisableLog("rdApp.error")

    spectra = reconstruct([
        (load_progress(args.gpu3_progress), load_order(args.order_gpu3)),
        (load_progress(args.gpu4_progress), load_order(args.order_gpu4)),
    ])
    indices = np.asarray(sorted(spectra), dtype=int)
    candidates = []
    groups = []
    labels = []
    for index in indices:
        for candidate in spectra[index]["by_key"].values():
            candidates.append(candidate)
            groups.append(spectra[index]["reference_key"])
            labels.append(candidate["label"])
    feature_names = sorted(candidates[0]["features"])
    x = np.asarray([[candidate["features"][name] for name in feature_names]
                    for candidate in candidates], dtype=float)
    y = np.asarray(labels, dtype=int)
    groups = np.asarray(groups)
    candidate_indices = np.repeat(indices, [len(spectra[i]["by_key"]) for i in indices])
    if len(y) != len(candidate_indices):
        raise ValueError("Candidate-to-spectrum alignment failed")

    baseline_scores = {int(i): {} for i in indices}
    model_score_percentile = {int(i): {} for i in indices}
    offsets = 0
    for index in indices:
        for candidate in spectra[int(index)]["by_key"].values():
            baseline_scores[int(index)][candidate["key"]] = math.log1p(candidate["frequency"])
            model_score_percentile[int(index)][candidate["key"]] = candidate["features"]["score_percentile_mean"]

    folds = GroupKFold(n_splits=FOLD_COUNT)
    oof_scores = {int(i): {} for i in indices}
    fold_by_group = {}
    for fold, (train_rows, test_rows) in enumerate(folds.split(x, y, groups), 1):
        train_groups = set(groups[train_rows])
        test_groups = set(groups[test_rows])
        if train_groups & test_groups:
            raise RuntimeError("Reference InChIKey leaked across CV folds")
        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                C=0.1,
                class_weight="balanced",
                max_iter=2000,
                solver="liblinear",
                random_state=42,
            ),
        )
        model.fit(x[train_rows], y[train_rows])
        probabilities = model.predict_proba(x[test_rows])[:, 1]
        for row_id, probability in zip(test_rows, probabilities):
            index = int(candidate_indices[row_id])
            oof_scores[index][candidates[row_id]["key"]] = float(probability)
        for group in test_groups:
            fold_by_group[group] = fold

    score_by_key = {
        "frequency": baseline_scores,
        "mean_chunk_score_percentile": model_score_percentile,
        "oof_logistic_ranker": oof_scores,
    }
    aggregate, per_spectrum = evaluate_order(spectra, score_by_key)
    paired = {}
    for metric in ("Accuracy@1", "Accuracy@5", "Accuracy@10",
                   "Morgan Tanimoto@10", "Tanimoto@10"):
        paired[metric] = paired_bootstrap(
            per_spectrum["frequency"][metric],
            per_spectrum["oof_logistic_ranker"][metric],
            BOOTSTRAP_SEED + len(paired),
        )
    report = {
        "protocol": "validation_100draw_grouped_oof_logistic_candidate_ranker_v1",
        "spectra": int(len(spectra)),
        "unique_accepted_candidates": int(len(candidates)),
        "positive_candidates": int(y.sum()),
        "candidate_pool_oracle_ceiling": int(aggregate["candidate_pool_oracle_spectra"]),
        "folds": FOLD_COUNT,
        "grouping": "full reference Standard InChIKey; no reference key crosses folds",
        "candidate_set": "unique valid, connected, formula-matched sampled candidates",
        "model": {
            "type": "StandardScaler + LogisticRegression",
            "C": 0.1,
            "class_weight": "balanced",
            "features": feature_names,
            "score_handling": "score ranks are computed within each 20-draw chunk; raw standardized scores are aggregated only for diagnostics",
        },
        "baselines_and_oof_results": aggregate,
        "paired_bootstrap_vs_frequency": {
            "replicates": BOOTSTRAP_REPLICATES,
            "seed": BOOTSTRAP_SEED,
            "metrics": paired,
        },
        "fold_by_reference_key": {key: fold_by_group[key] for key in sorted(fold_by_group)},
        "limitations": [
            "This is a validation-only diagnostic; do not use its OOF outputs as a test result.",
            "It reuses the Full Method's 100-draw validation candidate pool, not a Base-only pool.",
            "A ranker trained on validation labels is not a deployable test-time model.",
            "The five 20-draw chunks had chunk-relative ranking scores; within-chunk score percentile is used to avoid cross-chunk scale assumptions.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n",
                           encoding="utf-8")
    printable = {key: value for key, value in report.items()
                 if key != "fold_by_reference_key"}
    print(json.dumps(printable, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
