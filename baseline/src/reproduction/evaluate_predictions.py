#!/usr/bin/env python3
"""统一评估模型候选分子，并输出结果 JSON、CSV 和 Markdown 表格。

候选 JSONL 每行格式：
{"sample_id":"NIST20-0000001","candidates":[{"smiles":"CCO"}],"inference_seconds":0.12}

Top-k 约定：按原始输出名次取前 k 个候选，无效/重复候选不递补；MCES@k 取前 k
候选中的最小值；Tanimoto/Morgan Tanimoto@k 取最大值。分子式一致性@k
表示前 k 个候选中是否至少一个与目标分子式一致；FGSim 按第一候选计算；
MRR@10 只使用前 10 个名次。候选预算不足 k 时，@k 报告 N/A。
推理时间为每条谱图的平均秒数。
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
import os
import re
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterator

from progress_output import enable_progress_only_output


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TRUTH = ROOT / "data" / "Processed data" / "NIST20_reproduction" / "ground_truth.jsonl"
DEFAULT_OUTPUT = ROOT / "data" / "Results" / "NIST20_baselines"
TOP_K = (1, 5, 10)
SENTINEL = object()
EVALUATION_CACHE_VERSION = 1
_WORKER_CHEMISTRY = None
_WORKER_MCES_TIME_LIMIT = 600


def read_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path} 第 {line_number} 行不是有效 JSONL") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path} 第 {line_number} 行必须是 JSON 对象")
            yield row


def parse_prediction_arg(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("预测文件格式应为 模型名=路径")
    model, path = value.split("=", 1)
    if not model.strip() or not path.strip():
        raise argparse.ArgumentTypeError("预测文件格式应为 模型名=路径")
    return model.strip(), Path(path.strip())


def load_chemistry(skip_mces: bool = False):
    try:
        from rdkit import Chem, RDLogger
        from rdkit.Chem import AllChem, DataStructs, Descriptors, rdMolDescriptors
        from rdkit.DataStructs.cDataStructs import ExplicitBitVect
    except ImportError as exc:
        raise RuntimeError("统一分子结构评估需要 RDKit。") from exc
    RDLogger.DisableLog("rdApp.*")
    MCES, solver = None, None
    if not skip_mces:
        try:
            import pulp
            from myopic_mces import MCES
        except ImportError as exc:
            raise RuntimeError(
                "计算 MCES 需要 pulp、可用的 pulp 求解器和 myopic_mces；"
                "请安装依赖，或用 --skip-mces 明确跳过此指标。"
            ) from exc
        solvers = pulp.listSolvers(onlyAvailable=True)
        if not solvers:
            raise RuntimeError("没有检测到可用的 pulp 求解器，无法计算 MCES。")
        solver = solvers[0]
    functional_group_descriptors = [
        fn for name, fn in Descriptors.descList if name.startswith("fr_")
    ]
    if not functional_group_descriptors:
        raise RuntimeError("当前 RDKit 没有可用的 fr_* 官能团描述符。")
    return (
        Chem,
        AllChem,
        DataStructs,
        rdMolDescriptors,
        functional_group_descriptors,
        ExplicitBitVect,
        MCES,
        solver,
    )


def as_valid_mol(smiles: str, Chem):
    if not isinstance(smiles, str) or not smiles.strip():
        return None
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        Chem.SanitizeMol(mol)
        if len(Chem.GetMolFrags(mol)) != 1:
            return None
        return mol
    except Exception:
        return None


def make_functional_group_fp(mol, descriptors, ExplicitBitVect):
    fingerprint = ExplicitBitVect(len(descriptors))
    for bit, descriptor in enumerate(descriptors):
        if descriptor(mol) > 0:
            fingerprint.SetBit(bit)
    return fingerprint


def bit_tanimoto(left, right, DataStructs) -> float:
    return float(DataStructs.TanimotoSimilarity(left, right))


def evaluate_sample(
    truth: dict[str, Any],
    prediction: dict[str, Any],
    chemistry,
    mces_time_limit: int,
) -> dict[str, float]:
    (
        Chem,
        AllChem,
        DataStructs,
        rdMolDescriptors,
        fg_descriptors,
        ExplicitBitVect,
        MCES,
        solver,
    ) = chemistry
    target_key = str(truth.get("target_inchikey") or "")
    target_smiles = truth.get("target_smiles")
    target_mol = as_valid_mol(target_smiles, Chem)
    if not target_key or target_mol is None:
        raise ValueError(f"真值缺少有效 InChIKey/SMILES：{truth.get('sample_id')}")
    target_formula = str(truth.get("target_formula") or rdMolDescriptors.CalcMolFormula(target_mol))
    target_mces_mol = Chem.Mol(target_mol)
    Chem.RemoveStereochemistry(target_mces_mol)
    target_mces_smiles = Chem.MolToSmiles(target_mces_mol, canonical=True)
    target_bonds = target_mces_mol.GetNumBonds()

    target_rdk_fp = Chem.RDKFingerprint(target_mol)
    target_morgan_fp = AllChem.GetMorganFingerprintAsBitVect(target_mol, 2, nBits=2048)
    target_fg_fp = make_functional_group_fp(
        target_mol, fg_descriptors, ExplicitBitVect
    )

    raw_candidates = prediction.get("candidates", [])
    if not isinstance(raw_candidates, list):
        raise ValueError(f"candidates 必须是数组：{prediction.get('sample_id')}")

    candidates: list[dict[str, Any] | None] = []
    seen_keys: set[str] = set()
    for raw in raw_candidates:
        smiles = raw if isinstance(raw, str) else raw.get("smiles") if isinstance(raw, dict) else None
        mol = as_valid_mol(smiles, Chem)
        if mol is None:
            candidates.append(None)
            continue
        try:
            candidate_key = Chem.MolToInchiKey(mol).upper()
            if not candidate_key or candidate_key in seen_keys:
                candidates.append(None)
                continue
            seen_keys.add(candidate_key)
            candidate_rdk_fp = Chem.RDKFingerprint(mol)
            candidate_morgan_fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)
            candidate_fg_fp = make_functional_group_fp(
                mol, fg_descriptors, ExplicitBitVect
            )

            candidate_mces_mol = Chem.Mol(mol)
            Chem.RemoveStereochemistry(candidate_mces_mol)
            candidate_mces_smiles = Chem.MolToSmiles(candidate_mces_mol, canonical=True)
            if MCES is None:
                mces = None
            elif candidate_mces_smiles == target_mces_smiles:
                mces = 0.0
            else:
                try:
                    mces = float(
                        MCES(
                            target_mces_smiles,
                            candidate_mces_smiles,
                            solver=solver,
                            threshold=15,
                            always_stronger_bound=True,
                            solver_options={"msg": 0, "timeLimit": mces_time_limit},
                        )[1]
                    )
                except Exception:
                    # 与原评测一致，求解失败时按两图总键数惩罚。
                    mces = float(target_bonds + candidate_mces_mol.GetNumBonds())

            candidates.append(
                {
                    "inchikey": candidate_key,
                    "formula_match": rdMolDescriptors.CalcMolFormula(mol) == target_formula,
                    "mces": mces,
                    "tanimoto": bit_tanimoto(target_rdk_fp, candidate_rdk_fp, DataStructs),
                    "morgan_tanimoto": bit_tanimoto(
                        target_morgan_fp, candidate_morgan_fp, DataStructs
                    ),
                    "fgsim": float(DataStructs.TanimotoSimilarity(target_fg_fp, candidate_fg_fp)),
                }
            )
        except Exception:
            candidates.append(None)
            continue

    result: dict[str, float] = {}
    for k in TOP_K:
        top = [item for item in candidates[:k] if item is not None]
        result[f"accuracy@{k}"] = float(any(item["inchikey"] == target_key for item in top))
        result[f"mces@{k}"] = (
            None if MCES is None else
            min((item["mces"] for item in top), default=float(2 * target_bonds))
        )
        result[f"tanimoto@{k}"] = max((item["tanimoto"] for item in top), default=0.0)
        result[f"morgan_tanimoto@{k}"] = max(
            (item["morgan_tanimoto"] for item in top), default=0.0
        )
        if k in (1, 10):
            result[f"formula_consistency@{k}"] = float(any(item["formula_match"] for item in top))

    top_one = candidates[0] if candidates else None
    result["fgsim"] = top_one["fgsim"] if top_one else 0.0
    result["formula_consistency"] = float(top_one["formula_match"]) if top_one else 0.0
    rank = next(
        (index for index, item in enumerate(candidates, start=1) if item is not None and item["inchikey"] == target_key),
        None,
    )
    result["mrr"] = 1.0 / rank if rank is not None else 0.0
    result["mrr@10"] = 1.0 / rank if rank is not None and rank <= 10 else 0.0
    result["coverage"] = float(bool(top_one))

    inference_seconds = prediction.get("inference_seconds")
    if inference_seconds is None:
        raise ValueError(f"预测记录缺少 inference_seconds：{prediction.get('sample_id')}")
    elapsed = float(inference_seconds)
    if not math.isfinite(elapsed) or elapsed < 0:
        raise ValueError(f"预测记录的 inference_seconds 无效：{prediction.get('sample_id')}")
    result["inference_seconds"] = elapsed
    return result


def evaluate_file(
    model_name: str,
    truth_path: Path,
    prediction_path: Path,
    mces_time_limit: int,
    workers: int,
    output_dir: Path,
    candidate_budget: int | None = None,
    skip_mces: bool = False,
) -> dict[str, Any]:
    truth_count = _count_jsonl_rows(truth_path)
    prediction_count = _count_jsonl_rows(prediction_path)
    if truth_count != prediction_count:
        raise ValueError(
            f"{model_name}: 预测数与真值谱图数不一致，真值={truth_count:,}，"
            f"预测={prediction_count:,}"
        )
    if truth_count == 0:
        raise ValueError(f"{model_name}: 预测文件为空")
    count = truth_count
    max_slots = max(len(row.get("candidates", [])) for row in read_jsonl(prediction_path))
    if candidate_budget is not None and max_slots > candidate_budget:
        raise ValueError(f"{model_name}: 候选数 {max_slots} 超过指定预算 {candidate_budget}")
    available_budget = candidate_budget if candidate_budget is not None else max_slots

    cache_path = _evaluation_cache_path(
        model_name, truth_path, prediction_path, mces_time_limit, skip_mces
    )
    cached = _load_evaluation_cache(cache_path, count)
    if available_budget >= 10:
        cached = {index: row for index, row in cached.items()
                  if "formula_consistency@10" in row["metrics"]}
    progress_path = cache_path.with_suffix(".progress.json")
    print(
        f"{model_name} 评测进度：{len(cached):,}/{count:,} "
        f"({100 * len(cached) / count:.1f}%)，已复用缓存结果。",
        flush=True,
    )

    started = time.perf_counter()
    last_report = started
    last_report_completed = len(cached)
    progress_step = max(1, min(1_000, count // 100))
    records_read = 0
    pending = {}
    executor = None

    def report_progress(force: bool = False) -> None:
        nonlocal last_report, last_report_completed
        now = time.perf_counter()
        completed = len(cached)
        if not force and now - last_report < 15 and completed - last_report_completed < progress_step:
            return
        elapsed = now - started
        # Use this run's completed work for ETA; restored cache rows are already done.
        run_completed = max(0, completed - initial_cached_count)
        remaining = count - completed
        eta_minimum_samples = max(20, workers * 2)
        eta = 0.0 if not remaining else (
            elapsed / run_completed * remaining
            if run_completed >= eta_minimum_samples
            else None
        )
        active_ids = [sample_id for _, sample_id in pending.values()]
        percent = 100 * completed / count
        eta_text = f"{eta / 3600:.1f} 小时" if eta is not None else "估算中"
        print(
            f"  {model_name} 评测进度：{completed:,}/{count:,} ({percent:.1f}%)；"
            f"耗时 {elapsed / 60:.1f} 分钟，预计剩余 {eta_text}",
            flush=True,
        )
        _write_evaluation_progress(
            progress_path,
            {
                "model": model_name,
                "status": "running" if remaining else "completed",
                "completed": completed,
                "total": count,
                "percent": round(percent, 4),
                "elapsed_seconds": round(elapsed, 2),
                "eta_seconds": round(eta, 2) if eta is not None else None,
                "active_sample_ids": active_ids[:workers],
                "cache": str(cache_path),
            },
        )
        last_report = now
        last_report_completed = completed

    def collect_completed(cache_file, block: bool) -> None:
        nonlocal pending
        if not pending:
            return
        done, _ = wait(
            pending,
            timeout=15,
            return_when=FIRST_COMPLETED,
        )
        if not done:
            report_progress(force=True)
            if block:
                return
        for future in done:
            index, sample_id = pending.pop(future)
            result_index, result_sample_id, status, metrics = future.result()
            if result_index != index or result_sample_id != sample_id:
                raise RuntimeError(f"{model_name}: 评测 worker 返回了错误的记录编号")
            row = {
                "index": index,
                "sample_id": sample_id,
                "status": status,
                "metrics": metrics,
            }
            cache_file.write(json.dumps(row, ensure_ascii=False) + "\n")
            cache_file.flush()
            cached[index] = row
        report_progress()

    initial_cached_count = len(cached)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with cache_path.open("a", encoding="utf-8", newline="\n") as cache_file:
            for index, (truth, prediction) in enumerate(
                itertools.zip_longest(
                    read_jsonl(truth_path), read_jsonl(prediction_path), fillvalue=SENTINEL
                )
            ):
                records_read += 1
                if truth is SENTINEL or prediction is SENTINEL:
                    raise ValueError(f"{model_name}: 预测数与真值谱图数不一致")
                if truth.get("sample_id") != prediction.get("sample_id"):
                    raise ValueError(
                        f"{model_name}: sample_id 顺序不一致，真值={truth.get('sample_id')}，"
                        f"预测={prediction.get('sample_id')}"
                    )
                sample_id = str(truth.get("sample_id"))
                cached_row = cached.get(index)
                if cached_row is not None and cached_row.get("sample_id") == sample_id:
                    continue
                if cached_row is not None:
                    cached.pop(index)
                if executor is None:
                    executor = ProcessPoolExecutor(
                        max_workers=workers,
                        initializer=_initialize_evaluation_worker,
                        initargs=(mces_time_limit, skip_mces),
                    )
                future = executor.submit(
                    _evaluate_sample_task, index, truth, prediction
                )
                pending[future] = (index, sample_id)
                while len(pending) >= workers:
                    collect_completed(cache_file, block=True)
                if records_read % progress_step == 0:
                    report_progress()

            if records_read != count:
                raise ValueError(f"{model_name}: 实际读取 {records_read:,} 条，与文件行数不符")
            while pending:
                collect_completed(cache_file, block=True)
    except KeyboardInterrupt:
        report_progress(force=True)
        print(f"评测已中断；已完成结果保存在 {cache_path}，下次可自动续算。", flush=True)
        if executor is not None:
            executor.shutdown(wait=False, cancel_futures=True)
            executor = None
        raise
    except BaseException:
        if executor is not None:
            executor.shutdown(wait=False, cancel_futures=True)
            executor = None
        raise
    finally:
        if executor is not None:
            executor.shutdown(wait=True, cancel_futures=False)

    if len(cached) < count:
        raise RuntimeError(f"{model_name}: 评测结果不完整，完成 {len(cached):,}/{count:,} 条")
    report_progress(force=True)

    totals: defaultdict[str, float] = defaultdict(float)
    status_counts: Counter[str] = Counter()
    for index in range(count):
        row = cached.get(index)
        if row is None:
            raise RuntimeError(f"{model_name}: 缺少第 {index + 1:,} 条评测结果")
        if row.get("status"):
            status_counts[str(row["status"])] += 1
        for key, value in row["metrics"].items():
            if value is not None:
                totals[key] += float(value)
        # Older caches used the same Top-1 value without the @1 suffix.
        if "formula_consistency@1" not in row["metrics"]:
            totals["formula_consistency@1"] += float(row["metrics"]["formula_consistency"])

    result = {
        "model": model_name,
        "samples": count,
        "status_counts": dict(status_counts),
        "mces_evaluation": "skipped" if skip_mces else "computed",
        **{k: v / count for k, v in totals.items()},
    }
    if skip_mces:
        result.update({f"mces@{k}": None for k in TOP_K})
    # The caller's planned budget, when supplied, distinguishes missing
    # candidates from an experiment that never generated that rank.
    for k in TOP_K:
        if available_budget < k:
            for metric in ("accuracy", "mces", "tanimoto", "morgan_tanimoto"):
                result[f"{metric}@{k}"] = None
            if k in (1, 10):
                result[f"formula_consistency@{k}"] = None
    if available_budget < 10:
        result["mrr@10"] = None
    if status_counts.get("native_top1_only") == count:
        for metric in ("accuracy", "mces", "tanimoto", "morgan_tanimoto"):
            for k in (5, 10):
                result[f"{metric}@{k}"] = None
        result["mrr"] = None
        result["mrr@10"] = None
        result["formula_consistency@10"] = None
    return result


def _count_jsonl_rows(path: Path) -> int:
    with path.open("r", encoding="utf-8") as source:
        return sum(1 for line in source if line.strip())


def _available_cpu_count() -> int:
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except (AttributeError, OSError):
        return max(1, os.cpu_count() or 1)


def _evaluation_cache_path(
    model_name: str,
    truth_path: Path,
    prediction_path: Path,
    mces_time_limit: int,
    skip_mces: bool = False,
) -> Path:
    digest = hashlib.sha256()
    digest.update(f"cache-v{EVALUATION_CACHE_VERSION}\0{model_name}\0{mces_time_limit}".encode())
    if skip_mces:
        digest.update(b"\0skip-mces")
    for path in (truth_path, prediction_path):
        stat = path.stat()
        digest.update(f"\0{path.resolve()}\0{stat.st_size}\0{stat.st_mtime_ns}".encode())
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", model_name).strip("._") or "model"
    return prediction_path.parent / "evaluation_cache" / f"{slug}_{digest.hexdigest()[:16]}.jsonl"


def _load_evaluation_cache(path: Path, total: int) -> dict[int, dict[str, Any]]:
    cached: dict[int, dict[str, Any]] = {}
    if not path.is_file():
        return cached
    with path.open("r", encoding="utf-8") as source:
        for line in source:
            try:
                row = json.loads(line)
                index = int(row["index"])
                if (
                    0 <= index < total
                    and isinstance(row.get("sample_id"), str)
                    and isinstance(row.get("metrics"), dict)
                ):
                    cached[index] = row
            except (json.JSONDecodeError, KeyError, TypeError, ValueError):
                # A truncated final cache line is ignored and recalculated.
                continue
    return cached


def _write_evaluation_progress(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _initialize_evaluation_worker(mces_time_limit: int, skip_mces: bool = False) -> None:
    global _WORKER_CHEMISTRY, _WORKER_MCES_TIME_LIMIT
    _WORKER_CHEMISTRY = load_chemistry(skip_mces=skip_mces)
    _WORKER_MCES_TIME_LIMIT = mces_time_limit


def _evaluate_sample_task(index: int, truth: dict[str, Any], prediction: dict[str, Any]):
    if _WORKER_CHEMISTRY is None:
        raise RuntimeError("评测 worker 的化学工具尚未初始化")
    return (
        index,
        str(truth.get("sample_id")),
        prediction.get("status"),
        evaluate_sample(truth, prediction, _WORKER_CHEMISTRY, _WORKER_MCES_TIME_LIMIT),
    )


def result_columns() -> list[str]:
    columns = ["model"]
    for metric in ("accuracy", "mces", "tanimoto", "morgan_tanimoto"):
        columns.extend(f"{metric}@{k}" for k in TOP_K)
    columns.extend(("fgsim", "inference_seconds", "mrr@10",
                    "formula_consistency@1", "formula_consistency@10", "coverage", "samples"))
    return columns


def write_common_output_subset(
    truth_path: Path,
    predictions: list[tuple[str, Path]],
    output_dir: Path,
    mces_time_limit: int,
    skip_mces: bool,
) -> None:
    """Report metrics on samples where every model produced a valid molecule.

    This conditional comparison complements (and never replaces) the full-set
    metrics, where unsupported or empty outputs remain misses.
    """
    truth_rows = list(read_jsonl(truth_path))
    chemistry = load_chemistry(skip_mces=True)
    Chem = chemistry[0]
    valid_output_indices: dict[str, set[int]] = {}

    for model_name, prediction_path in predictions:
        rows = list(read_jsonl(prediction_path))
        if len(rows) != len(truth_rows):
            raise ValueError(f"{model_name}: 共同输出分析中的预测数与真值数不一致")
        valid_indices: set[int] = set()
        for index, (truth, prediction) in enumerate(zip(truth_rows, rows)):
            if truth.get("sample_id") != prediction.get("sample_id"):
                raise ValueError(
                    f"{model_name}: 共同输出分析中的 sample_id 顺序不一致，"
                    f"真值={truth.get('sample_id')}，预测={prediction.get('sample_id')}"
                )
            for raw in prediction.get("candidates", []):
                smiles = raw if isinstance(raw, str) else (
                    raw.get("smiles") if isinstance(raw, dict) else None
                )
                mol = as_valid_mol(smiles, Chem)
                if mol is not None:
                    try:
                        if Chem.MolToInchiKey(mol):
                            valid_indices.add(index)
                            break
                    except Exception:
                        continue
        valid_output_indices[model_name] = valid_indices

    common_indices = (
        set.intersection(*valid_output_indices.values())
        if valid_output_indices else set()
    )
    common_count = len(common_indices)
    common_rows: list[dict[str, Any]] = []

    for model_name, prediction_path in predictions:
        cache_path = _evaluation_cache_path(
            model_name, truth_path, prediction_path, mces_time_limit, skip_mces
        )
        cache = _load_evaluation_cache(cache_path, len(truth_rows))
        missing = [index for index in common_indices if index not in cache]
        if missing:
            raise RuntimeError(
                f"{model_name}: 共同输出分析缺少已完成的逐谱指标缓存，首个缺失行={missing[0]}"
            )

        metric_names = sorted({
            name
            for index in common_indices
            for name in cache[index].get("metrics", {})
        })
        metric_totals: defaultdict[str, float] = defaultdict(float)
        metric_counts: Counter[str] = Counter()
        status_counts: Counter[str] = Counter()
        for index in common_indices:
            row = cache[index]
            if row.get("status"):
                status_counts[str(row["status"])] += 1
            for name, value in row.get("metrics", {}).items():
                if value is not None:
                    metric_totals[name] += float(value)
                    metric_counts[name] += 1
        metrics = {
            name: (metric_totals[name] / metric_counts[name]
                   if metric_counts[name] else None)
            for name in metric_names
        }
        common_rows.append({
            "model": model_name,
            "valid_output_samples": len(valid_output_indices[model_name]),
            "valid_output_fraction": (
                len(valid_output_indices[model_name]) / len(truth_rows)
                if truth_rows else 0.0
            ),
            "common_output_samples": common_count,
            "status_counts": dict(status_counts),
            "metrics": metrics,
        })

    output_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "definition": (
            "Conditional metrics on sample IDs where every listed model produced "
            "at least one valid, connected, InChIKey-resolvable candidate. "
            "Full-test metrics remain the primary end-to-end result."
        ),
        "total_samples": len(truth_rows),
        "common_output_samples": common_count,
        "models": common_rows,
    }
    (output_dir / "common_output_subset.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    metric_names = sorted({
        name for row in common_rows for name in row["metrics"]
    })
    columns = [
        "model", "valid_output_samples", "valid_output_fraction",
        "common_output_samples", *metric_names,
    ]
    csv_path = output_dir / "common_output_subset.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=columns)
        writer.writeheader()
        for row in common_rows:
            writer.writerow({
                "model": row["model"],
                "valid_output_samples": row["valid_output_samples"],
                "valid_output_fraction": row["valid_output_fraction"],
                "common_output_samples": row["common_output_samples"],
                **row["metrics"],
            })

    md_path = output_dir / "common_output_subset.md"
    display_columns = [
        "model", "valid_output_samples", "common_output_samples",
        "accuracy@1", "accuracy@5", "accuracy@10",
        "mces@1", "mces@5", "mces@10",
    ]
    with md_path.open("w", encoding="utf-8", newline="\n") as target:
        target.write(
            f"共同有效输出子集：{common_count}/{len(truth_rows)} 张。"
            "这是条件比较；全量测试集结果仍作为端到端指标。\n\n"
        )
        target.write("| " + " | ".join(display_columns) + " |\n")
        target.write("| " + " | ".join("---" for _ in display_columns) + " |\n")
        for row in common_rows:
            values = []
            for column in display_columns:
                value = row["metrics"].get(column) if column not in row else row.get(column)
                if value is None:
                    values.append("N/A")
                elif column.startswith(("accuracy@", "formula_consistency@")) or column == "valid_output_fraction":
                    values.append(f"{100 * value:.2f}%")
                elif isinstance(value, float):
                    values.append(f"{value:.6g}")
                else:
                    values.append(str(value))
            target.write("| " + " | ".join(values) + " |\n")


def write_results(rows: list[dict[str, Any]], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / "metrics.json"
    metrics_tmp = metrics_path.with_name(metrics_path.name + ".tmp")
    metrics_tmp.write_text(
        json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    os.replace(metrics_tmp, metrics_path)

    columns = result_columns()
    csv_path = output_dir / "summary.csv"
    csv_tmp = csv_path.with_name(csv_path.name + ".tmp")
    with csv_tmp.open("w", encoding="utf-8-sig", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(csv_tmp, csv_path)

    markdown_path = output_dir / "summary.md"
    markdown_tmp = markdown_path.with_name(markdown_path.name + ".tmp")
    with markdown_tmp.open("w", encoding="utf-8", newline="\n") as target:
        headings = [
            f"Top-{column.split('@')[1]} {column.split('@')[0]}" if "@" in column else column
            for column in columns
        ]
        target.write("| " + " | ".join(headings) + " |\n")
        target.write("| " + " | ".join("---" for _ in columns) + " |\n")
        for row in rows:
            values = []
            for column in columns:
                value = row.get(column, "")
                if value is None:
                    values.append("N/A")
                elif column.startswith(("accuracy@", "formula_consistency@")) or column == "coverage":
                    values.append(
                        f"{100 * value:.2f}%" if isinstance(value, float) else str(value)
                    )
                else:
                    values.append(f"{value:.6g}" if isinstance(value, float) else str(value))
            target.write("| " + " | ".join(values) + " |\n")
    os.replace(markdown_tmp, markdown_path)


def main() -> int:
    parser = argparse.ArgumentParser(description="计算 Top-1/5/10 指标并汇总表格")
    parser.add_argument("--ground-truth", type=Path, default=DEFAULT_TRUTH)
    parser.add_argument(
        "--predictions",
        action="append",
        type=parse_prediction_arg,
        required=True,
        metavar="MODEL=JSONL",
        help="可重复传入，例如 --predictions DiffMS=results/DiffMS.jsonl",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--mces-time-limit", type=int, default=600)
    parser.add_argument("--skip-mces", action="store_true",
                        help="明确跳过 MCES（报告 N/A）；其余指标仍用完整测试集分母")
    parser.add_argument("--candidate-budget", type=int,
                        help="计划生成的每谱图候选数；不足预算的单条结果计为未命中")
    parser.add_argument(
        "--workers",
        type=int,
        default=0,
        help="MCES 评测 CPU 进程数；默认最多 8 个，并遵守当前 CPU 亲和性限制",
    )
    args = parser.parse_args()
    if (
        os.environ.get("MS2MOL_PROGRESS_ONLY") == "1"
        and os.environ.get("MS2MOL_FULL_LOG") != "1"
    ):
        enable_progress_only_output()
    if not args.ground_truth.is_file():
        raise FileNotFoundError(f"找不到真值 JSONL：{args.ground_truth}")
    if args.mces_time_limit <= 0 or (args.candidate_budget is not None and args.candidate_budget <= 0):
        raise ValueError("--mces-time-limit 和 --candidate-budget 必须大于零")
    workers = args.workers or int(
        os.environ.get("MS2MOL_EVAL_WORKERS", min(8, _available_cpu_count()))
    )
    if workers <= 0:
        raise ValueError("--workers / MS2MOL_EVAL_WORKERS 必须大于零")

    rows = []
    seen_models: set[str] = set()
    for model_name, prediction_path in args.predictions:
        if model_name in seen_models:
            raise ValueError(f"重复指定模型：{model_name}")
        if not prediction_path.is_file():
            raise FileNotFoundError(f"找不到 {model_name} 的预测文件：{prediction_path}")
        seen_models.add(model_name)
        print(f"正在评估 {model_name}……", flush=True)
        rows.append(
            evaluate_file(
                model_name,
                args.ground_truth,
                prediction_path,
                args.mces_time_limit,
                workers,
                args.output_dir,
                args.candidate_budget,
                args.skip_mces,
            )
        )
    write_results(rows, args.output_dir)
    write_common_output_subset(
        args.ground_truth,
        args.predictions,
        args.output_dir,
        args.mces_time_limit,
        args.skip_mces,
    )
    print(f"汇总表已写入：{args.output_dir}", flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"错误：{exc}", file=sys.stderr)
        raise
