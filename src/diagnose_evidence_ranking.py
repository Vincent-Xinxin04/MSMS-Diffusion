"""Cross-validate an in-model fragment-evidence reranker on saved candidates.

Candidate structures and evidence features are produced by our own diffusion
model. References are read only for post-hoc validation metrics and fold-local
weight selection; no candidate is generated or modified by this script.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator

from src.metrics.molecular_metrics import molecule_inchikey, smiles_inchikey


FEATURES = (
    "fragment_support_mean",
    "fragment_support_coverage",
    "fragment_bond_type_logp",
)


def _load_rows(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: JSON 损坏") from exc
            rows.append(row)
    if not rows:
        raise ValueError(f"没有候选记录：{path}")
    rows.sort(key=lambda row: int(row["input_index"]))
    indices = [int(row["input_index"]) for row in rows]
    if len(indices) != len(set(indices)):
        raise ValueError("progress 中 input_index 重复")
    return rows


def _zscore(values: list[float]) -> list[float]:
    array = np.asarray(values, dtype=np.float64)
    std = float(array.std())
    if not np.isfinite(std) or std < 1e-8:
        return [0.0] * len(values)
    return ((array - float(array.mean())) / std).tolist()


def _prepare(rows: list[dict], pool_size: int) -> list[dict]:
    morgan = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    prepared = []
    for row in rows:
        reference = row.get("reference")
        reference_mol = Chem.MolFromSmiles(reference) if reference else None
        if reference_mol is None:
            continue
        reference_key = molecule_inchikey(reference_mol)
        reference_fp = morgan.GetFingerprint(reference_mol)
        candidates, seen = [], set()
        sampled = sorted(
            row.get("sampled_candidates") or [],
            key=lambda candidate: float(candidate.get("ranking_score") or 0.0),
            reverse=True,
        )
        for candidate in sampled:
            smiles = candidate.get("accepted_smiles")
            key = smiles_inchikey(smiles)
            if not key or key in seen:
                continue
            seen.add(key)
            molecule = Chem.MolFromSmiles(smiles)
            if molecule is None:
                continue
            if any(feature not in candidate for feature in FEATURES):
                raise ValueError(
                    "候选缺少自有碎片证据分数；请用更新后的 src.sample.py "
                    "在验证集生成新候选，并使用新的输出目录。"
                )
            fp = morgan.GetFingerprint(molecule)
            candidates.append({
                "smiles": smiles,
                "key": key,
                "exact": key == reference_key,
                "morgan": float(DataStructs.TanimotoSimilarity(reference_fp, fp)),
                "fit": float(candidate.get("ranking_score") or 0.0),
                **{feature: float(candidate[feature]) for feature in FEATURES},
            })
        if not candidates:
            candidates = []
        candidates = candidates[:pool_size]
        for name in ("fit", *FEATURES):
            scores = _zscore([candidate[name] for candidate in candidates])
            for candidate, score in zip(candidates, scores):
                candidate[f"z_{name}"] = score
        prepared.append({
            "input_index": int(row["input_index"]),
            "reference_key": reference_key,
            "candidates": candidates,
            "sampled_count": len(row.get("sampled_candidates") or []),
        })
    if not prepared:
        raise ValueError("候选进度中没有可评估参考结构")
    return prepared


def _row_metrics(row: dict, alpha: float, feature: str) -> dict:
    ordered = sorted(
        row["candidates"],
        key=lambda candidate: candidate["z_fit"] + alpha * candidate[f"z_{feature}"],
        reverse=True,
    )
    result = {}
    for k in (1, 5, 10):
        top = ordered[:k]
        result[f"accuracy@{k}"] = any(candidate["exact"] for candidate in top)
        result[f"morgan@{k}"] = max((candidate["morgan"] for candidate in top), default=0.0)
    return result


def _aggregate(rows: list[dict], alpha: float, feature: str) -> dict:
    measured = [_row_metrics(row, alpha, feature) for row in rows]
    if not measured:
        return {"spectra": 0}
    return {
        "spectra": len(measured),
        **{key: float(np.mean([item[key] for item in measured]))
           for key in measured[0]},
    }


def _select_alpha(train_rows: list[dict], feature: str, grid: list[float]) -> float:
    # Top-1 exact match is the primary objective. Ties prefer Top-10 exact,
    # then Top-10 Morgan similarity, and finally the smaller intervention.
    best_alpha, best_key = 0.0, None
    for alpha in grid:
        measured = _aggregate(train_rows, alpha, feature)
        key = (
            measured["accuracy@1"], measured["accuracy@10"],
            measured["morgan@10"], -abs(alpha),
        )
        if best_key is None or key > best_key:
            best_alpha, best_key = alpha, key
    return best_alpha


def _cross_validate(rows: list[dict], feature: str, folds: int,
                    seed: int, grid: list[float]) -> dict:
    groups = sorted({row["reference_key"] for row in rows})
    random.Random(seed).shuffle(groups)
    fold_for_group = {key: rank % folds for rank, key in enumerate(groups)}
    out_of_fold = []
    selected_alphas = []
    for fold in range(folds):
        train = [row for row in rows if fold_for_group[row["reference_key"]] != fold]
        held_out = [row for row in rows if fold_for_group[row["reference_key"]] == fold]
        if not train or not held_out:
            raise ValueError(f"按 reference InChIKey 分组后第 {fold} 折为空")
        alpha = _select_alpha(train, feature, grid)
        selected_alphas.append(alpha)
        for row in held_out:
            item = dict(row)
            item["_oof_alpha"] = alpha
            out_of_fold.append(item)
    out_of_fold.sort(key=lambda row: row["input_index"])
    # Each spectrum retains its training-fold alpha for its held-out prediction.
    measured = [
        _row_metrics(row, row["_oof_alpha"], feature) for row in out_of_fold
    ]
    current = [_row_metrics(row, 0.0, feature) for row in out_of_fold]
    summary = {
        "folds": folds,
        "selected_alpha_by_fold": selected_alphas,
        "accuracy_primary_objective": "Top-1 exact, tie-break Top-10 exact then Morgan@10",
        "current_fit_only": {
            "spectra": len(current),
            **{key: float(np.mean([item[key] for item in current]))
               for key in current[0]},
        },
        "evidence_reranked_oof": {
            "spectra": len(measured),
            **{key: float(np.mean([item[key] for item in measured]))
               for key in measured[0]},
        },
        "paired_exact_changes": {
            f"top{k}": {
                "gained": sum(not old[f"accuracy@{k}"] and new[f"accuracy@{k}"]
                              for old, new in zip(current, measured)),
                "lost": sum(old[f"accuracy@{k}"] and not new[f"accuracy@{k}"]
                            for old, new in zip(current, measured)),
            }
            for k in (1, 5, 10)
        },
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--progress", type=Path, required=True,
                        help="更新版 src.sample.py 的逐谱图 progress.jsonl")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--pool-size", type=int, default=100,
                        help="每张谱图参与重排的候选池上限")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--alpha-min", type=float, default=-3.0)
    parser.add_argument("--alpha-max", type=float, default=3.0)
    parser.add_argument("--alpha-step", type=float, default=0.1)
    args = parser.parse_args()
    if args.pool_size < 1 or args.folds < 2 or args.alpha_step <= 0:
        parser.error("pool-size 必须为正，folds 至少为 2，alpha-step 必须为正")
    if args.alpha_min > args.alpha_max:
        parser.error("alpha-min 不能大于 alpha-max")

    rows = _prepare(_load_rows(args.progress), args.pool_size)
    folds = min(args.folds, len({row["reference_key"] for row in rows}))
    if folds < 2:
        parser.error("至少需要两条有参考结构的谱图")
    count = int(round((args.alpha_max - args.alpha_min) / args.alpha_step))
    grid = [args.alpha_min + index * args.alpha_step for index in range(count + 1)]
    result = {
        "protocol": "our_diffusion_candidate_pool_oof_fragment_evidence_rerank_v1",
        "source_progress": str(args.progress),
        "spectra": len(rows),
        "candidate_pool_size": args.pool_size,
        "mean_rankable_unique_candidates": float(
            np.mean([len(row["candidates"]) for row in rows])
        ),
        "reference_molecules": len({row["reference_key"] for row in rows}),
        "features": list(FEATURES),
        "score": "z(current diffusion fit score) + alpha * z(one in-model fragment feature)",
        "results": {
            feature: _cross_validate(rows, feature, folds, args.seed, grid)
            for feature in FEATURES
        },
        "leakage_note": (
            "Candidate features are computed by our model during generation. "
            "Reference structures are used only for fold-local weight selection "
            "and held-out validation metrics; never as ranking features."
        ),
    }
    destination = args.output or args.progress.with_name(
        args.progress.name.replace(".json.progress.jsonl", "_evidence_ranking_cv.json")
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                            encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"证据重排交叉验证报告: {destination}")


if __name__ == "__main__":
    main()
