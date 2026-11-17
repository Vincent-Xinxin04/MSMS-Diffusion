"""Rerank saved diffusion candidates without sampling another graph chain.

Only model fit scores, the input formula match flag, generated structures,
and connectivity are used. Reference structures are not read by this tool.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

from rdkit import Chem


def _read_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def _signature(path: Path) -> dict[str, str]:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return {"path": str(path.resolve()), "sha256": digest.hexdigest()}


def rerank(progress_rows: list[dict], input_rows: list[dict],
           candidate_budget: int, formula_bonus: float) -> tuple[list[dict], dict]:
    if len(progress_rows) != len(input_rows) or not progress_rows:
        raise ValueError("进度记录与标准输入数量不一致或为空")

    predictions = []
    candidate_total = 0
    for index, (progress, source) in enumerate(zip(progress_rows, input_rows)):
        if int(progress.get("input_index", -1)) != index:
            raise ValueError(f"第 {index + 1} 条进度记录的 input_index 不连续")
        sample_id = source.get("sample_id")
        if not isinstance(sample_id, str) or not sample_id:
            raise ValueError(f"第 {index + 1} 条标准输入缺少 sample_id")
        sampled = progress.get("sampled_candidates")
        if not isinstance(sampled, list):
            raise ValueError(f"第 {index + 1} 条进度记录缺少 sampled_candidates")

        started = time.perf_counter()
        ordered = sorted(
            sampled,
            key=lambda candidate: (
                float(candidate.get("ranking_score") or 0.0)
                + formula_bonus * bool(candidate.get("formula_match"))
            ),
            reverse=True,
        )
        selected = []
        seen_inchikeys = set()
        for candidate in ordered:
            smiles = candidate.get("raw_smiles")
            if not isinstance(smiles, str) or not smiles:
                continue
            try:
                molecule = Chem.MolFromSmiles(smiles)
                if molecule is None or len(Chem.GetMolFrags(molecule)) != 1:
                    continue
                inchikey = Chem.MolToInchiKey(molecule).upper()
            except Exception:
                continue
            if not inchikey or inchikey in seen_inchikeys:
                continue
            seen_inchikeys.add(inchikey)
            selected.append({"smiles": smiles})
            if len(selected) == candidate_budget:
                break

        rerank_seconds = time.perf_counter() - started
        candidate_total += len(selected)
        selected.extend([None] * (candidate_budget - len(selected)))
        inference_seconds = float(progress.get("sample_inference_seconds", 0.0))
        predictions.append({
            "sample_id": sample_id,
            "candidates": selected,
            "inference_seconds": inference_seconds + rerank_seconds,
        })

    manifest = {
        "protocol": "formula_bonus_connected_unique_rerank_v1",
        "candidate_budget": candidate_budget,
        "formula_bonus": formula_bonus,
        "score": "ranking_score + formula_bonus * formula_match",
        "filters": ["RDKit-valid", "single connected component", "unique InChIKey"],
        "spectra": len(predictions),
        "mean_unique_connected_candidates": candidate_total / len(predictions),
    }
    return predictions, manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--progress", type=Path, required=True,
                        help="src.sample 写出的逐谱图 progress.jsonl")
    parser.add_argument("--inputs", type=Path, required=True,
                        help="与 progress 行序一致、含 sample_id 的标准 JSONL 输入")
    parser.add_argument("--output", type=Path, required=True,
                        help="统一评测器可读的候选 JSONL 输出")
    parser.add_argument("--candidate-budget", type=int, default=10)
    parser.add_argument("--formula-bonus", type=float, default=4.0)
    args = parser.parse_args()
    if args.candidate_budget < 1 or not math.isfinite(args.formula_bonus):
        parser.error("candidate-budget 必须为正数，formula-bonus 必须有限")

    progress_path = args.progress.expanduser().resolve()
    inputs_path = args.inputs.expanduser().resolve()
    output_path = args.output.expanduser().resolve()
    progress_rows = _read_jsonl(progress_path)
    input_rows = _read_jsonl(inputs_path)
    predictions, manifest = rerank(
        progress_rows, input_rows, args.candidate_budget, args.formula_bonus
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="\n") as target:
        for row in predictions:
            target.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    manifest.update({
        "source_progress": _signature(progress_path),
        "standard_inputs": _signature(inputs_path),
        "output": str(output_path),
    })
    manifest_path = output_path.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                             encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
