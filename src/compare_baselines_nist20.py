"""Train copied baselines on a chosen split and evaluate on aligned test spectra.

The model input contains no target structure. Every prediction is scored by the
same evaluator against the same ordered list of spectra and reference SMILES.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
BASELINE_ROOT = ROOT / "baseline"
NIST_SDF = ROOT / "data" / "Raw data" / "NIST20 Data" / "hr_msms_nist.SDF"
DEFAULT_DATA = ROOT / "checkpoints" / "experiment_nist20_third" / "data"
DEFAULT_COMPARISON = ROOT / "checkpoints" / "experiment_nist20_third" / "baseline_comparison"
INPUT_FIELDS = (
    "formula", "precursor_mz", "precursor_type", "collision_energy",
    "spectrum_type", "instrument_type", "ion_mode", "peaks",
)
MIST_METHODS = {
    "MIST+Neuraldecipher": ("mist_neuraldecipher", "mist_neuraldecipher.py"),
    "MIST+MolForge": ("mist_molforge", "mist_molforge.py"),
    "MIST+MSNovelist": ("mist_msnovelist", "mist_msnovelist.py"),
}
OTHER_METHODS = {
    "DiffMS": "diffms.py",
    "FRIGID": "frigid.py",
    "MADGEN": "madgen.py",
    "MBGen": "mbgen.py",
}


def _signature(path: Path) -> dict:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return {"path": str(path), "sha256": digest.hexdigest()}


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as output:
        for row in rows:
            output.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def _reference_map(path: Path) -> dict[str, str]:
    with gzip.open(path, "rt", encoding="utf-8") as source:
        payload = json.load(source)
    structures = payload.get("structures", payload)
    if not isinstance(structures, dict):
        raise ValueError(f"参考结构文件格式错误: {path}")
    result = {}
    for key, value in structures.items():
        smiles = value if isinstance(value, str) else value.get("smiles") if isinstance(value, dict) else None
        if isinstance(smiles, str) and smiles:
            result[str(key).upper()] = smiles
    return result


def _model_peaks(peaks: object, sample_id: str) -> list[list[float]]:
    if not isinstance(peaks, list):
        raise ValueError(f"{sample_id}: peaks 不是数组")
    normalized = []
    for peak in peaks:
        if isinstance(peak, dict):
            values = (peak.get("mz"), peak.get("intensity"))
        elif isinstance(peak, (list, tuple)) and len(peak) >= 2:
            values = peak[:2]
        else:
            raise ValueError(f"{sample_id}: 峰格式不正确")
        try:
            pair = [float(value) for value in values]
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{sample_id}: 峰值不是数字") from exc
        if not all(math.isfinite(value) for value in pair):
            raise ValueError(f"{sample_id}: 存在非有限峰值")
        normalized.append(pair)
    return normalized


def prepare_inputs(data_dir: Path, comparison_dir: Path) -> list[dict]:
    samples_path = data_dir / "test_inputs.jsonl.gz"
    references_path = data_dir / "test_references.json.gz"
    for path in (samples_path, references_path):
        if not path.is_file():
            raise FileNotFoundError(f"缺少固定测试子集文件: {path}")
    signature = {
        "protocol": "nist20_same_subset_baseline_comparison_v1",
        "samples": _signature(samples_path),
        "references": _signature(references_path),
    }
    manifest_path = comparison_dir / "manifest.json"
    input_path = comparison_dir / "model_input.jsonl"
    truth_path = comparison_dir / "ground_truth.jsonl"
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        if previous.get("signature") != signature:
            raise ValueError(f"对比目录对应另一组数据，请换目录: {comparison_dir}")
        if not input_path.is_file() or not truth_path.is_file():
            raise ValueError(f"对比目录不完整，请检查: {comparison_dir}")
        rows = _read_jsonl(input_path)
        if len(rows) != int(previous["spectra"]):
            raise ValueError("缓存的基线输入数量与清单不符")
        return rows
    if input_path.exists() or truth_path.exists():
        raise ValueError(f"对比目录已有无清单的文件，请换目录: {comparison_dir}")

    references = _reference_map(references_path)
    inputs, truth = [], []
    with gzip.open(samples_path, "rt", encoding="utf-8") as source:
        for index, line in enumerate(source):
            if not line.strip():
                continue
            sample = json.loads(line)
            sample_id = f"NIST20-SUBSET-{len(inputs) + 1:07d}"
            key = str(sample.get("inchikey") or "").strip().upper()
            formula = sample.get("formula")
            if not key or not isinstance(formula, str) or not formula:
                raise ValueError(f"第 {index + 1} 条谱图缺少 InChIKey 或分子式")
            smiles = references.get(key)
            if smiles is None:
                raise ValueError(f"参考结构缺少 {key}")
            model_input = {"sample_id": sample_id}
            for field in INPUT_FIELDS:
                if field in sample and field != "peaks":
                    model_input[field] = sample[field]
            model_input["peaks"] = _model_peaks(sample.get("peaks"), sample_id)
            inputs.append(model_input)
            truth.append({
                "sample_id": sample_id,
                "target_inchikey": key,
                "target_smiles": smiles,
                "target_formula": formula,
            })
    if not inputs:
        raise ValueError("固定测试子集为空")
    _write_jsonl(input_path, inputs)
    _write_jsonl(truth_path, truth)
    manifest = {"signature": signature, "spectra": len(inputs)}
    temporary = manifest_path.with_name(manifest_path.name + ".tmp")
    temporary.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(manifest_path)
    print(f"已准备 {len(inputs)} 条相同测试谱图: {comparison_dir}", flush=True)
    return inputs


def _read_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def _validate_predictions(input_rows: list[dict], path: Path, top_k: int) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"缺少预测文件: {path}")
    predictions = _read_jsonl(path)
    if len(predictions) != len(input_rows):
        raise ValueError(f"{path}: 预测数量 {len(predictions)} != 测试谱图 {len(input_rows)}")
    for index, (source, prediction) in enumerate(zip(input_rows, predictions)):
        if prediction.get("sample_id") != source["sample_id"]:
            raise ValueError(f"{path}: 第 {index + 1} 条 sample_id 不匹配")
        if not isinstance(prediction.get("candidates"), list) or len(prediction["candidates"]) > top_k:
            raise ValueError(f"{path}: 第 {index + 1} 条候选数不符合 top_k={top_k}")


def convert_ours(input_rows: list[dict], output: Path, comparison_dir: Path,
                 top_k: int, truth_path: Path | None = None) -> Path:
    if not output.is_file():
        raise FileNotFoundError(f"缺少本方法推理结果: {output}")
    progress = Path(str(output) + ".progress.jsonl")
    if not progress.is_file():
        raise FileNotFoundError(f"缺少逐谱图推理时间文件: {progress}")
    effective_truth = truth_path or comparison_dir / "ground_truth.jsonl"
    source_state = {
        "output": _signature(output),
        "progress": _signature(progress),
        "truth": _signature(effective_truth),
        "top_k": top_k,
    }
    manifest_path = comparison_dir / "ours_conversion.json"
    target = comparison_dir / "ours.jsonl"
    if manifest_path.is_file():
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        if previous == source_state and target.is_file():
            _validate_predictions(input_rows, target, top_k)
            return target
    payload = json.loads(output.read_text(encoding="utf-8"))
    budget = int(payload.get("metrics", {}).get("samples_per_input", 0))
    if budget < top_k:
        raise ValueError(f"本方法每谱图只有 {budget} 个候选，无法评测 top_k={top_k}")
    results = payload.get("results")
    if not isinstance(results, list) or len(results) != len(input_rows) * budget:
        raise ValueError("本方法结果数量与相同测试谱图不匹配")
    progress_rows = _read_jsonl(progress)
    if len(progress_rows) != len(input_rows):
        raise ValueError("本方法逐谱图进度数量与测试谱图不匹配")
    truth_rows = _read_jsonl(effective_truth)
    if len(truth_rows) != len(input_rows):
        raise ValueError("测试真值数量与输入谱图不匹配")
    converted = []
    for index, input_row in enumerate(input_rows):
        group = results[index * budget:(index + 1) * budget]
        if any(int(row.get("input_index", -1)) != index or
               int(row.get("candidate_index", -1)) != rank
               for rank, row in enumerate(group)):
            raise ValueError(f"本方法第 {index + 1} 条谱图的候选顺序不正确")
        truth = truth_rows[index]
        if truth.get("sample_id") != input_row["sample_id"] or any(
            row.get("reference") != truth.get("target_smiles")
            or row.get("formula") != truth.get("target_formula")
            for row in group
        ):
            raise ValueError(
                f"本方法第 {index + 1} 条谱图的参考结构或分子式与测试子集不符；"
                "检查 --ours-output 是否来自同一批、同一顺序的谱图"
            )
        progress_row = progress_rows[index]
        if int(progress_row.get("input_index", -1)) != index:
            raise ValueError(f"本方法第 {index + 1} 条谱图的进度顺序不正确")
        elapsed = float(progress_row.get("sample_inference_seconds", -1))
        if not math.isfinite(elapsed) or elapsed < 0:
            raise ValueError(f"本方法第 {index + 1} 条谱图缺少推理耗时")
        candidates = []
        for row in group[:top_k]:
            smiles = row.get("smiles")
            candidates.append({"smiles": smiles} if isinstance(smiles, str) and smiles else None)
        converted.append({
            "sample_id": input_row["sample_id"],
            "candidates": candidates,
            "inference_seconds": elapsed,
        })
    _write_jsonl(target, converted)
    manifest_path.write_text(json.dumps(source_state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return target


def train_mist(method: str, data_dir: Path, comparison_dir: Path,
               gpus: list[int], seed: int) -> Path:
    if not NIST_SDF.is_file():
        raise FileNotFoundError(f"缺少根目录 NIST20 SDF: {NIST_SDF}")
    training_state = {
        "seed": seed,
        "train": _signature(data_dir / "train.json"),
        "validation": _signature(data_dir / "validation.json"),
    }
    state_path = comparison_dir / "training_subset.json"
    if state_path.is_file():
        if json.loads(state_path.read_text(encoding="utf-8")) != training_state:
            raise ValueError("基线训练目录对应另一组 train/validation 子集，请换 --comparison-dir")
    else:
        comparison_dir.mkdir(parents=True, exist_ok=True)
        state_path.write_text(json.dumps(training_state, ensure_ascii=False, indent=2) + "\n",
                              encoding="utf-8")
    slug, adapter = MIST_METHODS[method]
    checkpoint = (comparison_dir / "training" / slug /
                  f"seed_{seed}" / "best.pt")
    command = [
        sys.executable, str(BASELINE_ROOT / "src" / "reproduction" / adapter),
        "--train", "--split-dir", str(data_dir), "--sdf", str(NIST_SDF),
        "--run-dir", str(comparison_dir / "training"),
        "--data-cache-dir", str(comparison_dir / "training_cache"),
        "--seed", str(seed),
    ]
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, gpus))
    print(f"用固定 train/validation 子集训练 {method} decoder", flush=True)
    subprocess.run(command, cwd=BASELINE_ROOT, env=env, check=True)
    if not checkpoint.is_file():
        raise FileNotFoundError(f"训练结束但未找到权重: {checkpoint}")
    return checkpoint


def run_mist(method: str, input_rows: list[dict], input_path: Path,
             comparison_dir: Path, gpu: int, top_k: int, seed: int,
             mist_checkpoint_dir: Path) -> Path:
    slug, adapter = MIST_METHODS[method]
    output = comparison_dir / f"{slug}_seed{seed}_top{top_k}.jsonl"
    checkpoint = (comparison_dir / "training" / slug /
                  f"seed_{seed}" / "best.pt")
    if not (comparison_dir / "training_subset.json").is_file():
        raise ValueError("缺少基线训练子集记录，请先运行 --phase train")
    if not checkpoint.is_file():
        raise FileNotFoundError(
            f"缺少相同 train/validation 子集训练的 {method} decoder 权重: {checkpoint}\n"
            "先运行本脚本的 --phase train。"
        )
    mist_path = mist_checkpoint_dir / "checkpoints" / "mist_msg_aug.ckpt"
    if not mist_path.is_file() and mist_checkpoint_dir != BASELINE_ROOT / "baselines" / "FRIGID":
        raise FileNotFoundError(f"指定的 MIST 权重不存在: {mist_path}")
    sources = {
        "decoder": _signature(checkpoint),
        "input": _signature(input_path),
        "mist": str(mist_path.resolve()),
        "mist_size": mist_path.stat().st_size if mist_path.is_file() else None,
        "mist_mtime_ns": mist_path.stat().st_mtime_ns if mist_path.is_file() else None,
    }
    state_path = Path(str(output) + ".sources.json")
    if output.is_file() and state_path.is_file() and json.loads(
        state_path.read_text(encoding="utf-8")
    ) == sources:
        _validate_predictions(input_rows, output, top_k)
        print(f"复用 {method} 预测: {output}", flush=True)
        return output
    command = [
        sys.executable, str(BASELINE_ROOT / "src" / "reproduction" / adapter),
        "--input", str(input_path),
        "--output", str(output),
        "--checkpoint", str(checkpoint),
        "--top-k", str(top_k),
        "--mist-features", str(comparison_dir / "mist_morgan4096_probs.npy"),
        "--mist-checkpoint-dir", str(mist_checkpoint_dir),
        "--skip-evaluation",
    ]
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    print(f"运行 {method} 子集推理", flush=True)
    subprocess.run(command, cwd=BASELINE_ROOT, env=env, check=True)
    _validate_predictions(input_rows, output, top_k)
    sources["mist_size"] = mist_path.stat().st_size
    sources["mist_mtime_ns"] = mist_path.stat().st_mtime_ns
    state_path.write_text(json.dumps(sources, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return output


def train_msanchor(data_dir: Path, comparison_dir: Path,
                   gpus: list[int], seed: int) -> Path:
    if not NIST_SDF.is_file():
        raise FileNotFoundError(f"缺少根目录 NIST20 SDF: {NIST_SDF}")
    state = {
        "seed": seed,
        "train": _signature(data_dir / "train.json"),
        "validation": _signature(data_dir / "validation.json"),
    }
    state_path = comparison_dir / "msanchor_training_subset.json"
    if state_path.is_file():
        if json.loads(state_path.read_text(encoding="utf-8")) != state:
            raise ValueError("MSAnchor 训练数据已改变，请换 --comparison-dir")
    else:
        comparison_dir.mkdir(parents=True, exist_ok=True)
        state_path.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n",
                              encoding="utf-8")
    run_dir = comparison_dir / "training" / "msanchor"
    checkpoint = run_dir / f"stage2_seed_{seed}_best.pt"
    command = [
        sys.executable, str(BASELINE_ROOT / "src" / "reproduction" / "msanchor.py"),
        "--train", "--split-dir", str(data_dir), "--sdf", str(NIST_SDF),
        "--cache", str(comparison_dir / "training_cache" / "msanchor.sqlite3"),
        "--run-dir", str(run_dir), "--seed", str(seed),
    ]
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, gpus))
    print(f"MSAnchor 两阶段使用指定 train/validation 目录: {data_dir}", flush=True)
    subprocess.run(command, cwd=BASELINE_ROOT, env=env, check=True)
    if not checkpoint.is_file():
        raise FileNotFoundError(f"MSAnchor 训练结束但未找到权重: {checkpoint}")
    return checkpoint


def run_msanchor(input_rows: list[dict], input_path: Path,
                 comparison_dir: Path, data_dir: Path, gpu: int, top_k: int, seed: int) -> Path:
    if not (comparison_dir / "msanchor_training_subset.json").is_file():
        raise ValueError("缺少 MSAnchor 训练来源记录，请先运行 --phase train")
    run_dir = comparison_dir / "training" / "msanchor"
    checkpoint = run_dir / f"stage2_seed_{seed}_best.pt"
    if not checkpoint.is_file():
        raise FileNotFoundError(f"缺少 MSAnchor 权重: {checkpoint}")
    output = comparison_dir / f"msanchor_seed{seed}_top{top_k}.jsonl"
    if output.is_file() and output.stat().st_mtime_ns >= max(
            checkpoint.stat().st_mtime_ns,
            input_path.stat().st_mtime_ns):
        _validate_predictions(input_rows, output, top_k)
        print(f"复用 MSAnchor 预测: {output}", flush=True)
        return output
    command = [
        sys.executable, str(BASELINE_ROOT / "src" / "reproduction" / "msanchor.py"),
        "--infer", "--split-dir", str(data_dir), "--sdf", str(NIST_SDF),
        "--cache", str(comparison_dir / "training_cache" / "msanchor.sqlite3"),
        "--run-dir", str(run_dir),
        "--input", str(input_path),
        "--output", str(output), "--seed", str(seed),
        "--top-k", str(top_k), "--skip-evaluation",
    ]
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    print("运行 MSAnchor 子集推理", flush=True)
    subprocess.run(command, cwd=BASELINE_ROOT, env=env, check=True)
    _validate_predictions(input_rows, output, top_k)
    return output


def run_other(method: str, input_rows: list[dict], input_path: Path,
              comparison_dir: Path, data_dir: Path, gpu: int, top_k: int,
              seed: int, checkpoint: Path | None) -> Path:
    """Run the copied inference adapter with explicit root data and subset paths."""
    output = comparison_dir / f"{method.lower()}_seed{seed}_top{top_k}.jsonl"
    command = [
        sys.executable, str(BASELINE_ROOT / "src" / "reproduction" / OTHER_METHODS[method]),
        "--input", str(input_path), "--output", str(output),
        "--top-k", str(top_k), "--seed", str(seed), "--skip-evaluation",
    ]
    if checkpoint is not None:
        if method == "FRIGID":
            if not checkpoint.is_dir():
                raise FileNotFoundError(f"FRIGID 需要包含全部权重的目录: {checkpoint}")
            command.extend(("--checkpoint-dir", str(checkpoint)))
        else:
            if not checkpoint.is_file():
                raise FileNotFoundError(f"{method} 权重不存在: {checkpoint}")
            command.extend(("--checkpoint", str(checkpoint)))
    elif method in ("MADGEN", "MBGen"):
        raise ValueError(f"{method} 没有公开的端到端权重；请用 --other-checkpoint {method}=路径")
    if method == "FRIGID":
        command.append("--full")
    if method == "MADGEN":
        command.extend(("--retriever-dir", str(comparison_dir / "training" / "madgen_retriever")))
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    env["MSMS_DATA_ROOT"] = str(ROOT / "data")
    env["MSMS_SPLIT_DIR"] = str(data_dir)
    env["MSMS_PREPARED_DIR"] = str(comparison_dir)
    env["MSMS_MADGEN_RESULTS_DIR"] = str(comparison_dir / "training" / "madgen")
    print(f"运行 {method} 相同子集推理: {len(input_rows)} 条谱图", flush=True)
    subprocess.run(command, cwd=BASELINE_ROOT, env=env, check=True)
    _validate_predictions(input_rows, output, top_k)
    return output


def _prediction_arg(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("--baseline-prediction 应为 名称=JSONL路径")
    name, path = value.split("=", 1)
    if not name or not path:
        raise argparse.ArgumentTypeError("--baseline-prediction 应为 名称=JSONL路径")
    return name, Path(path).expanduser().resolve()


def ensure_neuraldecipher_runtime(comparison_dir: Path, mist_checkpoint_dir: Path) -> None:
    """Reuse the baseline project's separate Python 3.11 CDDD runtime."""
    runtime_dir = comparison_dir / "runtime"
    cddd_file = runtime_dir / "cddd_prefix.txt"
    prefix = cddd_file.read_text(encoding="utf-8").strip() if cddd_file.is_file() else ""
    if prefix and (Path(prefix) / "bin" / "python").is_file():
        os.environ["CDDD_CONDA_PREFIX"] = prefix
        print(f"复用 CDDD 环境: {prefix}", flush=True)
        return
    runtime_dir.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable,
        str(BASELINE_ROOT / "src" / "reproduction" / "prepare_mist_server_runtime.py"),
        "--prefix-file", str(runtime_dir / "frigid_prefix.txt"),
        "--cddd-prefix-file", str(cddd_file),
    ]
    if (mist_checkpoint_dir / "checkpoints" / "mist_msg_aug.ckpt").is_file():
        command.extend(("--mist-checkpoint-dir", str(mist_checkpoint_dir)))
    print("准备 Neuraldecipher 所需的独立 CDDD 环境和 MIST 权重", flush=True)
    subprocess.run(command, cwd=BASELINE_ROOT, check=True)
    prefix = cddd_file.read_text(encoding="utf-8").strip() if cddd_file.is_file() else ""
    if not prefix or not (Path(prefix) / "bin" / "python").is_file():
        raise RuntimeError("CDDD 环境准备结束，但未得到可用的 Python 路径")
    os.environ["CDDD_CONDA_PREFIX"] = prefix


def resolve_mist_checkpoint_dir(requested: Path | None) -> Path:
    """Prefer an existing sibling MS2Mol-baselines checkpoint over a download."""
    sibling = ROOT.parent / "MS2Mol-baselines" / "baselines" / "FRIGID"
    default = BASELINE_ROOT / "baselines" / "FRIGID"
    candidates = [requested.expanduser().resolve()] if requested else [sibling, default]
    for directory in candidates:
        checkpoint = directory / "checkpoints" / "mist_msg_aug.ckpt"
        if not checkpoint.is_file():
            continue
        if checkpoint.stat().st_size != 289_222_437:
            raise ValueError(f"MIST 权重大小不符，可能下载未完成: {checkpoint}")
        digest = hashlib.md5()
        with checkpoint.open("rb") as source:
            for chunk in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != "3e92179240e3043733627d720f4b7b86":
            raise ValueError(f"MIST 权重 MD5 不符: {checkpoint}")
        print(f"复用已校验的 MIST 权重: {checkpoint}", flush=True)
        return directory
    if requested:
        raise FileNotFoundError(f"指定目录缺少 checkpoints/mist_msg_aug.ckpt: {requested}")
    return default


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--test-input", type=Path,
                        help="已有的标准 JSONL 测试输入；省略时从 --data-dir/test_inputs.jsonl.gz 生成")
    parser.add_argument("--ground-truth", type=Path,
                        help="与 --test-input 对齐的标准 JSONL 真值")
    parser.add_argument("--comparison-dir", type=Path, default=DEFAULT_COMPARISON)
    parser.add_argument("--phase", choices=("train", "evaluate", "all"), default="all")
    parser.add_argument("--ours-output", type=Path,
                        help="本方法已完成的 test_samples.json")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--gpus", type=int, nargs="+", default=[2])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--models", choices=tuple(MIST_METHODS), nargs="*",
                        default=list(MIST_METHODS), help="要比较的 MIST 组合；默认三组")
    parser.add_argument("--mist-checkpoint-dir", type=Path,
                        help="已有 MIST 权重所在的 FRIGID 目录；默认优先复用相邻 MS2Mol-baselines 项目")
    parser.add_argument("--include-msanchor", action="store_true",
                        help="同时训练和评测 MSAnchor；原适配器两阶段均用 --data-dir")
    parser.add_argument("--other-models", choices=tuple(OTHER_METHODS), nargs="+", default=[],
                        help="额外运行已有权重的 DiffMS、FRIGID、MADGEN、MBGen 推理")
    parser.add_argument("--other-checkpoint", type=_prediction_arg, action="append", default=[],
                        help="额外方法权重，格式 方法名=权重路径，可重复")
    parser.add_argument("--baseline-prediction", type=_prediction_arg, action="append", default=[],
                        help="已有的相同子集预测，格式 名称=JSONL路径，可重复")
    parser.add_argument("--mces-time-limit", type=int, default=11)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.top_k < 1 or any(gpu < 0 for gpu in args.gpus) or args.mces_time_limit < 1 or args.workers < 1:
        parser.error("top-k、mces-time-limit、workers 必须大于零；GPU 编号不能为负")
    if args.phase != "train" and args.ours_output is None:
        parser.error("评测时必须提供 --ours-output")
    if args.include_msanchor and args.seed != 42:
        parser.error("当前 MSAnchor 适配器仅支持 seed 42")
    if len(args.models) != len(set(args.models)):
        parser.error("--models 不能重复指定同一方法")
    if len(args.other_models) != len(set(args.other_models)):
        parser.error("--other-models 不能重复指定同一方法")
    if not args.models and not args.include_msanchor and not args.other_models and not args.baseline_prediction:
        parser.error("至少指定一个 baseline")
    if args.phase == "train" and not args.models and not args.include_msanchor:
        parser.error("DiffMS/FRIGID/MADGEN/MBGen 在此入口仅支持已有权重推理")
    other_checkpoints = dict(args.other_checkpoint)
    if len(other_checkpoints) != len(args.other_checkpoint) or any(
        name not in OTHER_METHODS for name in other_checkpoints
    ):
        parser.error("--other-checkpoint 必须为不重复的 DiffMS/FRIGID/MADGEN/MBGen=路径")
    if (args.test_input is None) != (args.ground_truth is None):
        parser.error("--test-input 和 --ground-truth 必须同时指定")
    data_dir = args.data_dir.expanduser().resolve()
    comparison_dir = args.comparison_dir.expanduser().resolve()
    mist_checkpoint_dir = resolve_mist_checkpoint_dir(args.mist_checkpoint_dir) if args.models else None
    if "MIST+Neuraldecipher" in args.models:
        ensure_neuraldecipher_runtime(comparison_dir, mist_checkpoint_dir)
    if args.phase in ("train", "all"):
        for method in args.models:
            train_mist(method, data_dir, comparison_dir, args.gpus, args.seed)
        if args.include_msanchor:
            train_msanchor(data_dir, comparison_dir, args.gpus, args.seed)
    if args.phase == "train":
        return
    if args.test_input is None:
        input_rows = prepare_inputs(data_dir, comparison_dir)
        input_path = comparison_dir / "model_input.jsonl"
        truth_path = comparison_dir / "ground_truth.jsonl"
    else:
        input_path = args.test_input.expanduser().resolve()
        truth_path = args.ground_truth.expanduser().resolve()
        input_rows = _read_jsonl(input_path)
        truth_rows = _read_jsonl(truth_path)
        if len(input_rows) != len(truth_rows) or not input_rows:
            raise ValueError("测试输入与真值数量不一致或为空")
        if any(source.get("sample_id") != target.get("sample_id")
               for source, target in zip(input_rows, truth_rows)):
            raise ValueError("测试输入与真值的 sample_id 顺序不一致")
    ours = convert_ours(input_rows, args.ours_output.expanduser().resolve(),
                        comparison_dir, args.top_k, truth_path)
    predictions = [("Ours", ours)]
    for method in args.models:
        predictions.append((method, run_mist(method, input_rows, input_path, comparison_dir,
                                            args.gpus[0], args.top_k, args.seed,
                                            mist_checkpoint_dir)))
    if args.include_msanchor:
        predictions.append(("MSAnchor", run_msanchor(input_rows, input_path, comparison_dir,
                                                     data_dir, args.gpus[0], args.top_k, args.seed)))
    for method in args.other_models:
        predictions.append((method, run_other(method, input_rows, input_path, comparison_dir,
                                             data_dir, args.gpus[0], args.top_k, args.seed,
                                             other_checkpoints.get(method))))
    predictions.extend(args.baseline_prediction)
    names = [name for name, _ in predictions]
    if len(names) != len(set(names)):
        raise ValueError("预测模型名称重复")
    for _, path in predictions:
        _validate_predictions(input_rows, path, args.top_k)
    report_dir = comparison_dir / "report"
    command = [
        sys.executable, str(BASELINE_ROOT / "src" / "reproduction" / "evaluate_predictions.py"),
        "--ground-truth", str(truth_path),
        "--output-dir", str(report_dir),
        "--mces-time-limit", str(args.mces_time_limit),
        "--workers", str(args.workers),
    ]
    for name, path in predictions:
        command.extend(("--predictions", f"{name}={path}"))
    print(f"统一评测 {len(input_rows)} 条谱图: {', '.join(names)}", flush=True)
    subprocess.run(command, cwd=BASELINE_ROOT, check=True)
    print(f"结果表: {report_dir / 'summary.csv'}", flush=True)


if __name__ == "__main__":
    main()
