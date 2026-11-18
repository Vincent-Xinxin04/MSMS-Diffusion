"""Diagnose whether validation errors come from generation or candidate ranking.

Reads completed ``sample.py`` progress JSONL files. References are used only for
post-hoc validation metrics; this script never changes or reruns inference.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def _load_rows(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: JSON 不完整或损坏") from exc
    if not rows:
        raise ValueError(f"进度文件没有记录: {path}")
    rows.sort(key=lambda row: int(row["input_index"]))
    indices = [int(row["input_index"]) for row in rows]
    if len(indices) != len(set(indices)):
        raise ValueError(f"{path}: input_index 有重复")
    return rows


def _canonical(smiles: str | None, chem) -> str | None:
    if not smiles:
        return None
    molecule = chem.MolFromSmiles(smiles)
    return chem.MolToSmiles(molecule, canonical=True) if molecule is not None else None


def _evaluate(rows: list[dict], pool_size: int) -> tuple[dict, list[dict]]:
    from rdkit import Chem, DataStructs
    from rdkit.Chem import rdFingerprintGenerator
    from src.metrics.molecular_metrics import molecule_inchikey

    morgan = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    points = []
    mismatch_examples = []
    for row in rows:
        ref = _canonical(row.get("reference"), Chem)
        truth = Chem.MolFromSmiles(ref) if ref else None
        reference_key = molecule_inchikey(truth)
        fp = morgan.GetFingerprint(truth) if truth is not None else None

        def score(smiles: str | None) -> tuple[str | None, float, bool]:
            canonical = _canonical(smiles, Chem)
            mol = Chem.MolFromSmiles(canonical) if canonical else None
            sim = (float(DataStructs.TanimotoSimilarity(fp, morgan.GetFingerprint(mol)))
                   if fp is not None and mol is not None else 0.0)
            exact = (reference_key is not None
                     and molecule_inchikey(mol) == reference_key)
            return canonical, sim, exact

        ranked = row.get("ranked_candidates") or []
        sampled = row.get("sampled_candidates") or []
        # ranked_candidates preserves the actual production order, including the
        # padding slots. Oracle uses every sampled candidate, before dedup/filter.
        ranked_scored = [score(item.get("smiles")) for item in ranked[:pool_size]]
        sampled_scored = [score(item.get("raw_smiles")) for item in sampled]
        # Also report the oracle among candidates accepted by formula filtering.
        accepted_scored = [score(item.get("accepted_smiles")) for item in sampled
                           if item.get("accepted_smiles")]
        accepted_best = max((x[1] for x in accepted_scored), default=0.0)
        valid_mismatches = []
        for item, scored in zip(sampled, sampled_scored):
            if scored[0] is not None and not item.get("formula_match"):
                valid_mismatches.append((item, scored))
        best_mismatch = max(valid_mismatches, key=lambda pair: pair[1][1], default=None)
        if best_mismatch is not None:
            item, scored = best_mismatch
            mismatch_examples.append({
                "input_index": int(row["input_index"]),
                "target_formula": item.get("target_formula") or row.get("formula"),
                "generated_formula": item.get("generated_formula"),
                "raw_smiles": item.get("raw_smiles"),
                "morgan_similarity": scored[1],
                "accepted_oracle_morgan": accepted_best,
                "beats_all_accepted_candidates": scored[1] > accepted_best,
                "ranking_score": item.get("ranking_score"),
            })
        points.append({
            "input_index": int(row["input_index"]),
            "has_reference": ref is not None,
            "ranked_top1_morgan": ranked_scored[0][1] if ranked_scored else 0.0,
            "ranked_topk_morgan": max((x[1] for x in ranked_scored), default=0.0),
            "ranked_top1_exact": bool(ranked_scored and ranked_scored[0][2]),
            "ranked_topk_exact": any(x[2] for x in ranked_scored),
            "raw_oracle_morgan": max((x[1] for x in sampled_scored), default=0.0),
            "raw_oracle_exact": any(x[2] for x in sampled_scored),
            "accepted_oracle_morgan": max((x[1] for x in accepted_scored), default=0.0),
            "accepted_oracle_exact": any(x[2] for x in accepted_scored),
            "best_valid_formula_mismatch_morgan": best_mismatch[1][1] if best_mismatch else 0.0,
            "valid_formula_mismatch_count": len(valid_mismatches),
            "raw_valid_count": sum(x[0] is not None for x in sampled_scored),
            "sampled_count": len(sampled_scored),
            "accepted_count": len(accepted_scored),
            "formula_match_count": sum(bool(item.get("formula_match")) for item in sampled),
        })
    refs = [p for p in points if p["has_reference"]]
    if not refs:
        raise ValueError("进度记录中没有 reference，无法做结构匹配诊断")

    def mean(key: str) -> float:
        return sum(float(p[key]) for p in refs) / len(refs)

    summary = {
        "spectra": len(points), "reference_count": len(refs), "candidate_pool_size": pool_size,
        "ranked_top1_morgan": mean("ranked_top1_morgan"),
        "ranked_topk_morgan": mean("ranked_topk_morgan"),
        "ranked_top1_exact_rate": mean("ranked_top1_exact"),
        "ranked_topk_exact_rate": mean("ranked_topk_exact"),
        "raw_oracle_morgan": mean("raw_oracle_morgan"),
        "raw_oracle_exact_rate": mean("raw_oracle_exact"),
        "accepted_oracle_morgan": mean("accepted_oracle_morgan"),
        "accepted_oracle_exact_rate": mean("accepted_oracle_exact"),
        "ranking_morgan_headroom": mean("raw_oracle_morgan") - mean("ranked_topk_morgan"),
        "mean_raw_valid_candidates": sum(p["raw_valid_count"] for p in points) / len(points),
        "mean_accepted_candidates": sum(p["accepted_count"] for p in points) / len(points),
        "mean_formula_matching_candidates": sum(p["formula_match_count"] for p in points) / len(points),
        "spectra_with_valid_formula_mismatch_candidates": sum(
            p["valid_formula_mismatch_count"] > 0 for p in points),
        "mean_best_valid_formula_mismatch_morgan": sum(
            p["best_valid_formula_mismatch_morgan"] for p in refs) / len(refs),
        "valid_mismatch_candidates_beating_accepted_pool": sum(
            item["beats_all_accepted_candidates"] for item in mismatch_examples),
        "interpretation": (
            "精确命中 oracle 与实际 Top-k 相同：优先改善候选生成。"
            if mean("raw_oracle_exact") == mean("ranked_topk_exact") else
            "候选池有未进入实际 Top-k 的精确命中：检查排序与过滤。"
        ),
    }
    mismatch_examples.sort(key=lambda item: (item["beats_all_accepted_candidates"],
                                              item["morgan_similarity"]), reverse=True)
    return summary, points, mismatch_examples[:50]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--progress", type=Path, required=True,
                        help="sample.py 生成的 validation_*.json.progress.jsonl")
    parser.add_argument("--output", type=Path, default=None,
                        help="输出 JSON；默认写在 progress 文件旁")
    parser.add_argument("--pool-size", type=int, default=5,
                        help="实际排序候选数，默认 5")
    args = parser.parse_args()
    if args.pool_size < 1:
        parser.error("--pool-size 必须大于 0")
    rows = _load_rows(args.progress)
    summary, points, mismatch_examples = _evaluate(rows, args.pool_size)
    output = args.output or args.progress.with_name(args.progress.name.replace(
        ".json.progress.jsonl", "_ranking_diagnosis.json"))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({"source": str(args.progress), "summary": summary,
                                  "per_spectrum": points,
                                  "valid_formula_mismatch_examples": mismatch_examples},
                                 ensure_ascii=False, indent=2) + "\n",
                      encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"逐谱图诊断已保存: {output}")


if __name__ == "__main__":
    main()
