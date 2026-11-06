"""Summarize the existing pilot's generated graphs before a larger study."""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

from rdkit import Chem
from src.analysis.rdkit_functions import audit_smiles_graph_roundtrip


MAX_COMMON_VALENCE = {
    "C": 4, "N": 4, "O": 2, "F": 1, "Cl": 1, "Br": 1, "I": 1,
    "B": 3, "Si": 4, "P": 5, "S": 6,
}


def _element_counts(formula: str) -> dict[str, int]:
    return {element: int(amount or 1) for element, amount in
            re.findall(r"([A-Z][a-z]?)(\d*)", formula or "")}


def diagnose_resample(progress_path: Path) -> dict:
    components = Counter()
    hydrogen_deltas = Counter()
    valid_examples = []
    valid = 0
    with progress_path.open("r", encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            target = _element_counts(row["formula"])
            for candidate in row["sampled_candidates"]:
                smiles = candidate.get("raw_smiles")
                if not smiles:
                    continue
                molecule = Chem.MolFromSmiles(smiles)
                if molecule is None:
                    continue
                valid += 1
                parts = len(Chem.GetMolFrags(molecule))
                generated = _element_counts(candidate.get("generated_formula"))
                delta = generated.get("H", 0) - target.get("H", 0)
                components[parts] += 1
                hydrogen_deltas[delta] += 1
                if len(valid_examples) < 12:
                    valid_examples.append({
                        "input_index": row["input_index"], "smiles": smiles,
                        "target_formula": row["formula"],
                        "generated_formula": candidate.get("generated_formula"),
                        "connected_components": parts, "hydrogen_delta": delta,
                    })
    return {"valid_candidates": valid,
            "connected_components": dict(sorted(components.items())),
            "hydrogen_delta_generated_minus_target": dict(sorted(hydrogen_deltas.items())),
            "valid_examples": valid_examples}


def diagnose(progress_path: Path) -> dict:
    failures = Counter()
    overfull_elements = Counter()
    aromatic_by_failure = Counter()
    examples = []
    references = {}
    spectra = candidates = valid = formula_matches = 0
    with progress_path.open("r", encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            spectra += 1
            reference = row.get("reference")
            if reference:
                references[reference] = None
            for candidate in row["sampled_candidates"]:
                candidates += 1
                valid += bool(candidate.get("raw_smiles"))
                formula_matches += bool(candidate.get("formula_match"))
                diagnostic = candidate.get("decode_diagnostic") or {}
                if candidate.get("raw_smiles"):
                    continue
                failure = f"{diagnostic.get('stage', 'unknown')}:{diagnostic.get('error_type') or 'unknown'}"
                failures[failure] += 1
                bond_counts = diagnostic.get("bond_type_counts") or {}
                if bond_counts.get("aromatic", 0):
                    aromatic_by_failure[failure] += 1
                for atom in diagnostic.get("atom_valences") or []:
                    element = atom.get("element")
                    maximum = MAX_COMMON_VALENCE.get(element)
                    if maximum is not None and float(atom.get("bond_order_sum", 0)) > maximum:
                        overfull_elements[element] += 1
                if len(examples) < 12:
                    examples.append({
                        "input_index": row.get("input_index"),
                        "failure": failure,
                        "error": diagnostic.get("error"),
                        "bond_type_counts": bond_counts,
                        "aromatic_atom_count": diagnostic.get("aromatic_atom_count"),
                        "atom_valences": diagnostic.get("atom_valences"),
                    })
    if not spectra:
        raise ValueError(f"推理进度没有谱图记录: {progress_path}")
    roundtrip_failures = []
    for reference in references:
        check = audit_smiles_graph_roundtrip(reference)
        if not check["ok"]:
            roundtrip_failures.append({"reference": reference, "error": check["error"]})
    return {
        "spectra": spectra,
        "sampled_candidates": candidates,
        "raw_valid_count": valid,
        "raw_validity": valid / candidates,
        "formula_match_count": formula_matches,
        "formula_match_rate": formula_matches / candidates,
        "decode_failures": dict(failures),
        "failures_with_aromatic_bonds": dict(aromatic_by_failure),
        "atoms_above_common_valence_limit": dict(overfull_elements),
        "reference_roundtrip_checked": len(references),
        "reference_roundtrip_failures": roundtrip_failures[:20],
        "reference_roundtrip_failure_count": len(roundtrip_failures),
        "failure_examples": examples,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path,
                        default=Path("checkpoints/pilot_nist20_seed42_gpu2"))
    parser.add_argument("--resample", action="store_true",
                        help="复用已有检查点，在同一批 50 条验证谱图上检验修复后的采样")
    parser.add_argument("--gpu", type=int, default=2)
    args = parser.parse_args()
    if args.resample:
        root = Path(__file__).resolve().parents[1]
        split = root / "data" / "Processed data" / "NIST20_json_split_seed42"
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
        resample_report = {}
        for arm in ("global_only", "full"):
            arm_dir = args.run_dir / arm
            output = arm_dir / "validation_inference_nh_final8_v1.json"
            if not output.is_file():
                command = [sys.executable, "-m", "src.sample",
                           "--config", str(arm_dir / "run_config.yaml"),
                           "--checkpoint", str(arm_dir / "latest.pt"),
                           "--samples", str(split / "validation.json"),
                           "--reference-file", str(split / "references" / "validation_references.json.gz"),
                           "--output", str(output), "--device", "cuda", "--seed", "42",
                           "--samples-per-input", "1", "--final-step-attempts", "8",
                           "--max-samples", "50"]
                if Path(str(output) + ".state.json").is_file():
                    command.append("--resume")
                subprocess.run(command, cwd=root, env=env, check=True)
            metrics = json.loads(output.read_text(encoding="utf-8"))["metrics"]
            print(f"{arm} 复测: 初始有效率={metrics['initial_validity']:.3f}, "
                  f"补抽后有效率={metrics['validity']:.3f}, "
                  f"初始分子式匹配={metrics['initial_formula_match']:.3f}, "
                  f"补抽后分子式匹配={metrics['formula_match']:.3f}, "
                  f"Accuracy@1={metrics['Accuracy@1']:.3f}", flush=True)
            detail = diagnose_resample(Path(str(output) + ".progress.jsonl"))
            resample_report[arm] = detail
            print(f"{arm} 合法图分析: 连通分量数={detail['connected_components']}, "
                  f"生成氢数减目标氢数={detail['hydrogen_delta_generated_minus_target']}", flush=True)
        detail_path = args.run_dir / "resample_diagnosis.json"
        detail_path.write_text(json.dumps(resample_report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"合法图样例: {detail_path}", flush=True)
        return
    report = {}
    for arm in ("global_only", "full"):
        progress = args.run_dir / arm / "validation_inference.json.progress.jsonl"
        if not progress.is_file():
            raise FileNotFoundError(f"缺少 pilot 生成诊断文件: {progress}")
        report[arm] = diagnose(progress)
    output = args.run_dir / "diagnosis.json"
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    for arm, result in report.items():
        print(f"{arm}: valid={result['raw_valid_count']}/{result['sampled_candidates']}, "
              f"formula={result['formula_match_count']}/{result['sampled_candidates']}, "
              f"roundtrip_failures={result['reference_roundtrip_failure_count']}/"
              f"{result['reference_roundtrip_checked']}, "
              f"decode_failures={result['decode_failures']}", flush=True)
    print(f"详细诊断: {output}", flush=True)


if __name__ == "__main__":
    main()
