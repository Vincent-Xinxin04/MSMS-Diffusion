"""Offline analysis of all sampled graphs, including formula-mismatched graphs."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator

from src.analysis.rdkit_functions import molecule_formula, parse_formula_counts
from src.compare_guidance_nist20 import _resolve_study_dir
from src.evaluate_bond_ranking import _file_state


def _hydrogen_count(formula: str) -> int | None:
    counts = parse_formula_counts(formula)
    return None if counts is None else counts.get("H", 0) + counts.get("D", 0)


def _analyze(path: Path, morgan) -> tuple[list[dict], dict]:
    rows = []
    components = Counter()
    hydrogen_deltas = Counter()
    bond_deltas = Counter()
    heavy_formula_mismatches = 0
    valid_candidates = formula_candidates = connected_candidates = 0
    total_candidates = 0
    with path.open("r", encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            record = json.loads(line)
            candidates = record["sampled_candidates"]
            reference = Chem.MolFromSmiles(record["reference"]) if record.get("reference") else None
            if reference is None:
                raise ValueError(f"缺少有效参考结构: {path}, input={record.get('input_index')}")
            truth_morgan = morgan.GetFingerprint(reference)
            truth_rdk = Chem.RDKFingerprint(reference)
            target_h = _hydrogen_count(record["formula"])
            target_counts = parse_formula_counts(record["formula"]) or {}
            scored = []
            for candidate in candidates:
                total_candidates += 1
                formula_candidates += int(bool(candidate.get("formula_match")))
                raw = candidate.get("raw_smiles")
                mol = Chem.MolFromSmiles(raw) if raw else None
                if mol is None:
                    scored.append((0.0, 0.0, False, float(candidate.get("ranking_score") or -1e9)))
                    continue
                valid_candidates += 1
                count = len(Chem.GetMolFrags(mol))
                components[count] += 1
                connected_candidates += int(count == 1)
                generated_formula = molecule_formula(mol)
                observed_h = _hydrogen_count(generated_formula)
                if observed_h is not None and target_h is not None:
                    hydrogen_deltas[observed_h - target_h] += 1
                observed_counts = parse_formula_counts(generated_formula) or {}
                heavy_formula_mismatches += int(
                    {k: v for k, v in observed_counts.items() if k not in ("H", "D")}
                    != {k: v for k, v in target_counts.items() if k not in ("H", "D")}
                )
                bond_deltas[mol.GetNumBonds() - reference.GetNumBonds()] += 1
                scored.append((
                    DataStructs.TanimotoSimilarity(morgan.GetFingerprint(mol), truth_morgan),
                    DataStructs.TanimotoSimilarity(Chem.RDKFingerprint(mol), truth_rdk),
                    True, float(candidate.get("ranking_score") or 0.0),
                ))
            # Raw ranking uses only chemical validity and model fit; formula and
            # reference structure are never used to order candidates.
            order = sorted(range(len(scored)), key=lambda i: (scored[i][2], scored[i][3]), reverse=True)
            ranked = [scored[i] for i in order]
            rows.append({
                "input_index": int(record["input_index"]),
                "reference_smiles": Chem.MolToSmiles(reference),
                "raw_morgan_top1": ranked[0][0],
                "raw_morgan_top5": max(item[0] for item in ranked[:5]),
                "raw_rdk_top1": ranked[0][1],
                "raw_rdk_top5": max(item[1] for item in ranked[:5]),
                "any_valid": float(any(item[2] for item in scored)),
                "formula_at5": float(any(bool(item.get("formula_match")) for item in candidates[:5])),
            })
    if not rows or total_candidates != len(rows) * 5:
        raise ValueError(f"采样记录不完整或候选数不为 5: {path}")
    rows.sort(key=lambda row: row["input_index"])
    if [row["input_index"] for row in rows] != list(range(len(rows))):
        raise ValueError(f"输入索引不连续: {path}")
    aggregate = {name: float(np.mean([row[name] for row in rows]))
                 for name in rows[0] if name not in ("input_index", "reference_smiles")}
    aggregate.update({
        "spectra": len(rows), "candidates": total_candidates,
        "raw_valid_fraction": valid_candidates / total_candidates,
        "candidate_formula_fraction": formula_candidates / total_candidates,
        "connected_fraction_among_valid": connected_candidates / max(valid_candidates, 1),
        "heavy_formula_mismatch_fraction_among_valid": heavy_formula_mismatches / max(valid_candidates, 1),
        "component_count_among_valid": dict(sorted(components.items())),
        "generated_minus_target_hydrogen_among_valid": dict(sorted(hydrogen_deltas.items())),
        "generated_minus_reference_bonds_among_valid": dict(sorted(bond_deltas.items())),
    })
    return rows, aggregate


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-dir", type=Path)
    args = parser.parse_args()
    study = _resolve_study_dir(args.study_dir)
    paths = {
        "global_only": study / "global_only/validation_inference.json.progress.jsonl",
        "full": study / "full/validation_inference.json.progress.jsonl",
        "valence_only": study / "diagnostics/guidance_inference/valence_only.json.progress.jsonl",
        "no_correction": study / "diagnostics/guidance_inference/no_correction.json.progress.jsonl",
    }
    signature = {name: _file_state(path) for name, path in paths.items()}
    morgan = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    per_input, summary = {}, {}
    for name, path in paths.items():
        per_input[name], summary[name] = _analyze(path, morgan)
    indices = [row["input_index"] for row in per_input["full"]]
    if any([row["input_index"] for row in records] != indices for records in per_input.values()):
        raise ValueError("四组输入分子或顺序不一致")
    references = [row["reference_smiles"] for row in per_input["full"]]
    if any([row["reference_smiles"] for row in records] != references for records in per_input.values()):
        raise ValueError("四组参考分子不一致")
    rng = np.random.default_rng(42)
    comparisons = {}
    for name in ("global_only", "valence_only", "no_correction"):
        comparisons[name] = {}
        for metric in ("raw_morgan_top1", "raw_morgan_top5", "raw_rdk_top1", "raw_rdk_top5", "formula_at5"):
            differences = np.array([a[metric] - b[metric] for a, b in zip(per_input["full"], per_input[name])])
            samples = rng.integers(0, len(indices), size=(1000, len(indices)))
            interval = np.quantile(differences[samples].mean(1), [0.025, 0.975])
            comparisons[name][metric] = {"full_minus_comparator": float(differences.mean()),
                                         "paired_molecule_95pct": interval.tolist()}
    report = {"protocol": "offline_raw_sampled_candidates; invalid_similarity_zero; formula_ungated",
              "inputs": signature, "summary": summary, "paired_comparisons": comparisons}
    output = study / "diagnostics/guidance_inference/raw_structure_analysis.json"
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"原始生成结构分析：{output}", flush=True)
    for name, values in summary.items():
        print(f"{name}: Morgan@1={values['raw_morgan_top1']:.4f}, "
              f"Morgan@5={values['raw_morgan_top5']:.4f}, valid={values['raw_valid_fraction']:.3f}, "
              f"connected|valid={values['connected_fraction_among_valid']:.3f}, "
              f"Formula@5={values['formula_at5']:.3f}", flush=True)


if __name__ == "__main__":
    main()
