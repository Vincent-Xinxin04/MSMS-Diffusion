"""Fixed-molecule NIST20 comparison of base diffusion and fragment guidance."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import random
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parents[1]
SPLIT_DIR = ROOT / "data" / "Processed data" / "NIST20_json_split_seed42"
ANNOTATION_DIR = Path(str(SPLIT_DIR) + "_annotation_chem")


def _path(value: str) -> Path:
    path = Path(value).expanduser()
    return (path if path.is_absolute() else ROOT / path).resolve()


def _run(command: list[str], env: dict[str, str]) -> None:
    print("\n$ " + subprocess.list2cmdline(command), flush=True)
    subprocess.run(command, cwd=ROOT, env=env, check=True)


def _load_references(split: str) -> dict:
    path = SPLIT_DIR / "references" / f"{split}_references.json.gz"
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        payload = json.load(stream)
    structures = payload.get("structures")
    if not isinstance(structures, dict):
        raise ValueError(f"参考表缺少 structures: {path}")
    return {str(key).strip().upper(): value for key, value in structures.items()
            if (isinstance(value, str) and value) or
            (isinstance(value, dict) and isinstance(value.get("smiles"), str)
             and value["smiles"])}


def _select_keys(structures: dict, count: int, seed: int, split: str) -> list[str]:
    eligible = sorted(str(key).strip().upper() for key in structures)
    if len(eligible) < count:
        raise ValueError(f"{split} 只有 {len(eligible)} 个参考分子，少于请求的 {count} 个")
    return sorted(eligible, key=lambda key: hashlib.sha256(
        f"{seed}:{split}:{key}".encode("utf-8")
    ).digest())[:count]


def _source_state(path: Path) -> dict:
    stat = path.stat()
    return {"path": str(path.resolve()), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def _write_gzip_jsonl(path: Path, rows: list[dict]) -> None:
    temporary = path.with_name(path.name + ".tmp")
    with gzip.open(temporary, "wt", encoding="utf-8", compresslevel=1) as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    os.replace(temporary, path)


def _cached_annotation_shards(split: str) -> tuple[Path, ...]:
    """Use a complete cache of already-expanded records, never parse the source SDF/JSON."""
    source = (ANNOTATION_DIR / f"{split}_annotation.json.gz").resolve()
    state = _source_state(source)
    cache_root = source.parent / ".training_shards"
    candidates = []
    for directory in cache_root.glob(f"{source.name}.*"):
        manifest_path = directory / "manifest.json"
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            signature = manifest["signature"]
            outputs = manifest["outputs"]
            if (signature.get("schema_version") != 1
                    or signature.get("source_path") != state["path"]
                    or signature.get("source_size") != state["size"]
                    or signature.get("source_mtime_ns") != state["mtime_ns"]
                    or not signature.get("retain_unannotated")
                    or len(outputs) != signature.get("num_shards")):
                continue
            paths = tuple(directory / f"part-{index:05d}.jsonl.gz"
                          for index in range(len(outputs)))
            if not all(path.is_file() and path.stat().st_size == record.get("size")
                       and path.name == record.get("name")
                       for path, record in zip(paths, outputs)):
                continue
            candidates.append(paths)
        except (OSError, ValueError, TypeError, KeyError, AttributeError):
            continue
    if not candidates:
        raise FileNotFoundError(
            f"未找到 {split} 的完整训练注释分片缓存: {cache_root}。"
            "请先确认服务器上已有 .training_shards；本实验不会重新扫描原始注释。"
        )
    selected = min(candidates, key=len)
    print(f"从已有 {split} 注释分片抽取固定子集: {selected[0].parent}", flush=True)
    return selected


def _make_subset(
    split: str, keys: list[str], max_spectra: int, seed: int, directory: Path,
    structures: dict, shard_paths: tuple[Path, ...],
) -> tuple[Path, Path | None, Path | None, dict]:
    selected = set(keys)
    reservoirs: dict[str, list[dict]] = {key: [] for key in keys}
    seen = defaultdict(int)
    rngs = {key: random.Random(int.from_bytes(hashlib.sha256(
        f"{seed}:{split}:{key}:spectra".encode("utf-8")
    ).digest()[:8], "big")) for key in keys}
    cache_manifest = json.loads((shard_paths[0].parent / "manifest.json").read_text(encoding="utf-8"))
    total_records = cache_manifest.get("record_count") or None
    with tqdm(total=total_records, desc=f"筛选 {split} 固定子集", unit="spectrum",
              dynamic_ncols=True, mininterval=2) as progress:
        pending = 0
        for shard_path in shard_paths:
            with gzip.open(shard_path, "rt", encoding="utf-8") as stream:
                for line in stream:
                    pending += 1
                    if pending == 256:
                        progress.update(pending)
                        pending = 0
                    row = json.loads(line)
                    record = row.get("original_record") or {}
                    key = str(record.get("inchikey") or "").strip().upper()
                    if key not in selected:
                        continue
                    seen[key] += 1
                    bucket = reservoirs[key]
                    if len(bucket) < max_spectra:
                        bucket.append(row)
                    else:
                        index = rngs[key].randrange(seen[key])
                        if index < max_spectra:
                            bucket[index] = row
        if pending:
            progress.update(pending)

    retained_keys = [key for key in keys if reservoirs[key]]
    if len(retained_keys) < int(0.8 * len(keys)):
        raise ValueError(
            f"{split} 有效分子仅 {len(retained_keys)}/{len(keys)}；检查注释与参考表是否匹配"
        )
    rows = [row for key in retained_keys for row in reservoirs[key]]
    annotation_path = directory / f"{split}_annotation.jsonl.gz"
    _write_gzip_jsonl(annotation_path, rows)
    counts = defaultdict(int)
    for row in rows:
        counts[str(row.get("status") or "unknown")] += 1
    (directory / f"{split}_annotation.jsonl.gz.manifest.json").write_text(
        json.dumps({"counts": {"spectra": dict(counts)}}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    reference_path = None
    inference_path = None
    if split == "train":
        reference_path = directory / "train_references.json.gz"
        temporary = reference_path.with_name(reference_path.name + ".tmp")
        with gzip.open(temporary, "wt", encoding="utf-8", compresslevel=1) as stream:
            json.dump({"split": "train", "structures": {
                key: structures[key] for key in retained_keys
            }}, stream, ensure_ascii=False)
        os.replace(temporary, reference_path)
    else:
        # One held-out spectrum per molecule avoids overweighting replicated spectra.
        inference_path = directory / "validation_inputs.jsonl.gz"
        inference_rows = []
        for key in retained_keys:
            record = dict(reservoirs[key][0]["original_record"])
            record.pop("smiles", None)
            record.pop("annotation", None)
            inference_rows.append(record)
        _write_gzip_jsonl(inference_path, inference_rows)
    return annotation_path, reference_path, inference_path, {
        "molecules": len(retained_keys), "spectra": len(rows), "status_counts": dict(counts),
        "key_sha256": hashlib.sha256("\n".join(retained_keys).encode("utf-8")).hexdigest(),
        "source_shard_cache": str(shard_paths[0].parent),
    }


def _paired_comparison(base: list[dict], full: list[dict],
                       base_progress: list[dict], full_progress: list[dict],
                       budget: int, seed: int) -> dict:
    from rdkit import Chem

    def indicators(rows: list[dict], progress: list[dict]) -> list[dict]:
        grouped = defaultdict(list)
        for row in rows:
            grouped[int(row["input_index"])].append(row)
        result = []
        for index in sorted(grouped):
            if index >= len(progress) or int(progress[index]["input_index"]) != index:
                raise ValueError("生成进度与排名结果的验证谱图索引不一致")
            group = sorted(grouped[index], key=lambda row: row["candidate_index"])
            if len(group) != budget:
                raise ValueError(f"输入 {index} 的候选数不等于 {budget}")
            sampled = progress[index]["sampled_candidates"]
            if len(sampled) != budget:
                raise ValueError(f"输入 {index} 的原始候选数不等于 {budget}")
            ref = Chem.MolFromSmiles(group[0]["reference"]) if group[0].get("reference") else None
            truth = Chem.MolToSmiles(ref) if ref else None
            exact = []
            for row in group:
                mol = Chem.MolFromSmiles(row["smiles"]) if row.get("smiles") else None
                exact.append(int(truth is not None and mol is not None and Chem.MolToSmiles(mol) == truth))
            result.append({
                "initial_raw_validity": sum(bool(candidate.get("initial_raw_valid"))
                                             for candidate in sampled) / budget,
                "initial_formula_match": sum(bool(candidate.get("initial_formula_match"))
                                              for candidate in sampled) / budget,
                "raw_validity": sum(bool(candidate.get("raw_smiles")) for candidate in sampled) / budget,
                "raw_formula_match": sum(bool(candidate.get("formula_match")) for candidate in sampled) / budget,
                "Accuracy@1": exact[0], "Accuracy@5": int(any(exact[:5])),
            })
        return result

    a, b = indicators(base, base_progress), indicators(full, full_progress)
    if len(a) != len(b) or not a:
        raise ValueError("两组验证谱图数量不一致，无法做配对比较")
    rng = random.Random(seed + 9137)
    report = {"paired_molecules": len(a)}
    for metric in a[0]:
        differences = [y[metric] - x[metric] for x, y in zip(a, b)]
        draws = sorted(sum(differences[rng.randrange(len(a))] for _ in a) / len(a)
                       for _ in range(1000))
        report[metric] = {
            "global_only": sum(x[metric] for x in a) / len(a),
            "full": sum(y[metric] for y in b) / len(b),
            "full_minus_global_only": sum(differences) / len(a),
            "bootstrap_95pct": [draws[24], draws[974]],
        }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpus", nargs="+", type=int, default=[2, 3, 4, 5])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-molecules", type=int, default=1024)
    parser.add_argument("--train-spectra-per-molecule", type=int, default=4)
    parser.add_argument("--val-molecules", type=int, default=256)
    parser.add_argument("--val-spectra-per-molecule", type=int, default=2)
    parser.add_argument("--eval-molecules", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--samples-per-input", type=int, default=5)
    parser.add_argument("--final-step-attempts", type=int, default=8)
    parser.add_argument("--encoder-checkpoint", default="checkpoints/pilot_nist20_seed42_gpu2/encoder/best.pt")
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()
    if not args.gpus or len(set(args.gpus)) != len(args.gpus) or any(gpu < 0 for gpu in args.gpus):
        parser.error("--gpus 必须是互不重复的非负 GPU 编号")
    for name in ("train_molecules", "train_spectra_per_molecule", "val_molecules",
                 "val_spectra_per_molecule", "eval_molecules", "epochs", "batch_size", "samples_per_input",
                 "final_step_attempts"):
        if getattr(args, name) < 1:
            parser.error(f"--{name.replace('_', '-')} 必须大于 0")
    if args.eval_molecules > args.val_molecules:
        parser.error("--eval-molecules 不能超过 --val-molecules")
    encoder = _path(args.encoder_checkpoint)
    if not encoder.is_file():
        raise FileNotFoundError(f"请先完成小实验的第一阶段编码器: {encoder}")
    gpu_names = "_".join(map(str, args.gpus))
    output = _path(args.output_dir or f"checkpoints/study_nist20_seed{args.seed}_gpu{gpu_names}")
    data_dir = output / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    sources = [ANNOTATION_DIR / f"{split}_annotation.json.gz" for split in ("train", "validation")]
    sources += [SPLIT_DIR / "references" / f"{split}_references.json.gz" for split in ("train", "validation")]
    plan = {"seed": args.seed, "gpus": args.gpus, "train_molecules": args.train_molecules,
            "train_spectra_per_molecule": args.train_spectra_per_molecule,
            "val_molecules": args.val_molecules,
            "val_spectra_per_molecule": args.val_spectra_per_molecule,
            "eval_molecules": args.eval_molecules,
            "epochs": args.epochs, "batch_size": args.batch_size,
            "samples_per_input": args.samples_per_input,
            "final_step_attempts": args.final_step_attempts,
            "encoder": _source_state(encoder), "sources": [_source_state(path) for path in sources]}
    plan_path = output / "plan.json"
    if plan_path.is_file() and json.loads(plan_path.read_text(encoding="utf-8")) != plan:
        raise ValueError(f"实验设置或输入文件已变化，请使用新的 --output-dir: {output}")
    plan_path.write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8")
    subset_manifest = data_dir / "manifest.json"
    if subset_manifest.is_file():
        subset = json.loads(subset_manifest.read_text(encoding="utf-8"))
        required = ("train_annotation.jsonl.gz", "validation_annotation.jsonl.gz",
                    "train_references.json.gz", "validation_inputs.jsonl.gz")
        missing = [name for name in required if not (data_dir / name).is_file()]
        if missing:
            raise FileNotFoundError(f"固定子集清单存在，但文件缺失: {missing}")
    else:
        train_refs, val_refs = _load_references("train"), _load_references("validation")
        train_keys = _select_keys(train_refs, args.train_molecules, args.seed, "train")
        val_keys = _select_keys(val_refs, args.val_molecules, args.seed, "validation")
        train_connectivity = {key.split("-")[0] for key in train_keys}
        overlap = train_connectivity & {key.split("-")[0] for key in val_keys}
        if overlap:
            raise ValueError(f"训练和验证子集存在相同连接结构: {len(overlap)}")
        train_shards = _cached_annotation_shards("train")
        val_shards = _cached_annotation_shards("validation")
        train_ann, train_ref, _, train_stats = _make_subset(
            "train", train_keys, args.train_spectra_per_molecule, args.seed, data_dir,
            train_refs, train_shards,
        )
        val_ann, _, val_input, val_stats = _make_subset(
            "validation", val_keys, args.val_spectra_per_molecule, args.seed, data_dir,
            val_refs, val_shards,
        )
        subset = {"train": train_stats, "validation": val_stats}
        subset_manifest.write_text(json.dumps(subset, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"固定子集: {subset}", flush=True)
    if subset["validation"]["molecules"] < args.eval_molecules:
        raise ValueError("固定验证子集的有效分子数少于 --eval-molecules")

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, args.gpus))
    env["OMP_NUM_THREADS"] = "1"
    train_ann = data_dir / "train_annotation.jsonl.gz"
    val_ann = data_dir / "validation_annotation.jsonl.gz"
    train_ref = data_dir / "train_references.json.gz"
    val_input = data_dir / "validation_inputs.jsonl.gz"
    from src.sample import load_inference_samples, load_reference_smiles

    inference_samples = load_inference_samples(str(val_input))
    reference_smiles = load_reference_smiles(str(SPLIT_DIR / "references/validation_references.json.gz"))
    if len(inference_samples) != subset["validation"]["molecules"]:
        raise ValueError("固定验证输入有样本被采样器过滤；请检查分子式和峰列表")
    if any(str(sample.get("inchikey") or "").strip().upper() not in reference_smiles
           for sample in inference_samples):
        raise ValueError("固定验证输入缺少参考 SMILES，不能计算配对结构指标")
    results = {}
    for ablation in ("global_only", "full"):
        arm = output / ablation
        checkpoint = arm / "latest.pt"
        command = [sys.executable, "-m", "torch.distributed.run", "--standalone",
                   "--nnodes=1", f"--nproc_per_node={len(args.gpus)}", "-m", "src.train",
                   "--config", str(ROOT / "configs/config.yaml"),
                   "--train-annotations", str(train_ann), "--val-annotations", str(val_ann),
                   "--train-references", str(train_ref),
                   "--global-spectrum-encoder-checkpoint", str(encoder),
                   "--seed", str(args.seed), "--epochs", str(args.epochs),
                   "--batch-size", str(args.batch_size), "--loader-workers", "0",
                   "--prior-workers", "4", "--checkpoint-every-steps", "50",
                   "--ablation", ablation, "--run-dir", str(arm),
                   "--set", "model.timesteps=500", "general.device=cuda",
                   "model.fragment_local_bond_chunk=16", "model.fragment_local_bond_checkpoint=false"]
        if checkpoint.is_file():
            command.extend(("--resume", str(checkpoint)))
        _run(command, env)
        inference = arm / "validation_inference.json"
        if not inference.is_file():
            sample = [sys.executable, "-m", "src.sample", "--config", str(arm / "run_config.yaml"),
                      "--checkpoint", str(checkpoint), "--samples", str(val_input),
                      "--reference-file", str(SPLIT_DIR / "references/validation_references.json.gz"),
                      "--output", str(inference), "--device", "cuda", "--seed", str(args.seed),
                      "--samples-per-input", str(args.samples_per_input),
                      "--final-step-attempts", str(args.final_step_attempts),
                      "--max-samples", str(args.eval_molecules)]
            if Path(str(inference) + ".state.json").is_file():
                sample.append("--resume")
            _run(sample, env)
        payload = json.loads(inference.read_text(encoding="utf-8"))
        progress = [json.loads(line) for line in Path(str(inference) + ".progress.jsonl").read_text(
            encoding="utf-8").splitlines() if line.strip()]
        log = (arm / "train.log").read_text(encoding="utf-8")
        diagnostic_names = ("L_diff", "L_diff_bond", "L_diff_none",
                            "bond_presence_precision", "bond_presence_recall",
                            "bond_type_accuracy", "true_bonds_per_molecule",
                            "pred_bonds_per_molecule", "expected_bonds_per_molecule")
        diagnostics = {
            phase: {name: [float(value) for value in re.findall(
                rf"{phase}/{name}=([0-9.eE+-]+)", log)] for name in diagnostic_names}
            for phase in ("train", "val")
        }
        results[ablation] = {"edge_diagnostics_by_epoch": diagnostics,
                             "metrics": payload["metrics"],
                             "results": payload["results"], "progress": progress}
        (output / "summary.json").write_text(json.dumps({"plan": plan, "subset": subset,
            "arms": {name: {key: value for key, value in result.items() if key not in ("results", "progress")}
                     for name, result in results.items()}}, ensure_ascii=False, indent=2), encoding="utf-8")
    comparison = _paired_comparison(results["global_only"]["results"],
                                    results["full"]["results"],
                                    results["global_only"]["progress"],
                                    results["full"]["progress"],
                                    args.samples_per_input, args.seed)
    summary_path = output / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["paired_comparison"] = comparison
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n对照实验完成：{summary_path}", flush=True)


if __name__ == "__main__":
    main()
