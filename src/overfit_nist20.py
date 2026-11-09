"""64-molecule memorization check for global_only versus full on one GPU.

The subset comes only from the existing fixed study data. Train inputs used for
sampling have their SMILES removed; references are supplied after generation.
"""
from __future__ import annotations

import argparse
import copy
import gzip
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import torch

from src.datasets.fegdif_dataset import FEGDiffAnnotationDataset
from src.evaluate_bond_ranking import DEFAULT_STUDY, _file_state
from src.utils import load_config


ROOT = Path(__file__).resolve().parents[1]
ARMS = ("global_only", "full")
MOLECULES = 64
BATCH_SIZE = 16
UPDATES = 400
EPOCHS = UPDATES // (MOLECULES // BATCH_SIZE)
MILESTONES = (100, 400)


def _write_jsonl(path: Path, records: list[dict]) -> None:
    temporary = path.with_name(path.name + ".tmp")
    with gzip.open(temporary, "wt", encoding="utf-8", compresslevel=1) as stream:
        for row in records:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    os.replace(temporary, path)


def _prepare_subset(study: Path, output: Path, cfg) -> list[str]:
    data = output / "data"
    data.mkdir(parents=True, exist_ok=True)
    source = study / "data/train_annotation.jsonl.gz"
    with gzip.open(study / "data/train_references.json.gz", "rt", encoding="utf-8") as stream:
        references = json.load(stream)["structures"]
    dataset = FEGDiffAnnotationDataset(str(source), list(cfg.dataset.atom_types),
                                       num_bond_types=int(cfg.dataset.num_bond_types),
                                       max_peaks=int(cfg.dataset.max_peaks), shuffle=False)
    rows, keys = [], []
    seen = set()
    for row in dataset._iter_records(shard=False):
        key = str((row.get("original_record") or {}).get("inchikey") or "").strip().upper()
        if not key or key in seen or key not in references:
            continue
        seen.add(key)
        sample = dataset._to_sample(copy.deepcopy(row))
        if sample is None or int(sample["A"][..., 1:].sum()) == 0:
            continue
        keys.append(key)
        rows.append(row)
        if len(rows) == MOLECULES:
            break
    if len(rows) != MOLECULES:
        raise ValueError(f"固定 study 训练子集中仅找到 {len(rows)} 个可用分子")
    annotation = data / "train_annotation.jsonl.gz"
    _write_jsonl(annotation, rows)
    counts = {}
    for row in rows:
        status = str(row.get("status") or "unknown")
        counts[status] = counts.get(status, 0) + 1
    (data / "train_annotation.jsonl.gz.manifest.json").write_text(
        json.dumps({"counts": {"spectra": counts}}, ensure_ascii=False, indent=2), encoding="utf-8")
    references_path = data / "train_references.json.gz"
    temporary = references_path.with_name(references_path.name + ".tmp")
    with gzip.open(temporary, "wt", encoding="utf-8", compresslevel=1) as stream:
        json.dump({"split": "train", "structures": {key: references[key] for key in keys}},
                  stream, ensure_ascii=False)
    os.replace(temporary, references_path)
    inputs = []
    for row in rows[:8]:
        record = dict(row["original_record"])
        record.pop("smiles", None)
        record.pop("annotation", None)
        inputs.append(record)
    _write_jsonl(data / "train_inputs_8.jsonl.gz", inputs)
    (data / "subset.json").write_text(
        json.dumps({"molecules": MOLECULES, "spectra": len(rows), "inchikeys": keys,
                    "sampled_inference_molecules": keys[:8]}, ensure_ascii=False, indent=2),
        encoding="utf-8")
    return keys


def _run(command: list[str], environment: dict[str, str]) -> None:
    print("\n$ " + subprocess.list2cmdline(command), flush=True)
    subprocess.run(command, cwd=ROOT, env=environment, check=True)


def _training_metrics(log_path: Path, epoch: int) -> dict[str, float]:
    marker = f"[epoch {epoch}/{EPOCHS}] "
    lines = [line for line in log_path.read_text(encoding="utf-8").splitlines()
             if line.startswith(marker)]
    if not lines:
        raise ValueError(f"训练日志缺少第 {epoch} 轮记录：{log_path}")
    pairs = re.findall(r"([a-z]+/[A-Za-z0-9_]+)=([0-9.eE+-]+)", lines[-1])
    values = {name: float(value) for name, value in pairs}
    required = ("train/L_diff", "train/L_diff_bond", "train/L_diff_none",
                "train/true_bonds_per_molecule", "train/expected_bonds_per_molecule")
    if any(name not in values for name in required):
        raise ValueError(f"第 {epoch} 轮日志缺少必要诊断：{log_path}")
    return values


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-dir", type=Path, default=DEFAULT_STUDY)
    parser.add_argument("--encoder-checkpoint", type=Path,
                        default=ROOT / "checkpoints/pilot_nist20_seed42_gpu2/encoder/best.pt")
    parser.add_argument("--gpu", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if args.gpu < 0:
        parser.error("--gpu 必须为非负编号")
    study = args.study_dir.resolve()
    encoder = args.encoder_checkpoint.resolve()
    output = (args.output_dir or ROOT / f"checkpoints/overfit_nist20_seed{args.seed}_gpu{args.gpu}").resolve()
    source = study / "data/train_annotation.jsonl.gz"
    source_references = study / "data/train_references.json.gz"
    plan = {"study_annotation": _file_state(source), "study_references": _file_state(source_references),
            "encoder": _file_state(encoder), "seed": args.seed, "gpu": args.gpu,
            "molecules": MOLECULES, "batch_size": BATCH_SIZE, "updates": UPDATES,
            "milestones": MILESTONES, "train_is_validation": True}
    output.mkdir(parents=True, exist_ok=True)
    plan_path = output / "plan.json"
    if plan_path.exists():
        if json.loads(plan_path.read_text(encoding="utf-8")) != json.loads(json.dumps(plan)):
            raise ValueError(f"已有过拟合实验使用了不同输入或设置，请指定新的 --output-dir: {output}")
        required = ("train_annotation.jsonl.gz", "train_annotation.jsonl.gz.manifest.json",
                    "train_references.json.gz", "train_inputs_8.jsonl.gz", "subset.json")
        if any(not (output / "data" / name).is_file() for name in required):
            raise FileNotFoundError("实验计划存在，但固定子集文件不完整")
        keys = json.loads((output / "data/subset.json").read_text(encoding="utf-8"))["inchikeys"]
    else:
        if (output / "data").exists() and any((output / "data").iterdir()):
            raise ValueError(f"已有未登记的子集文件，请指定新的 --output-dir: {output}")
        cfg = load_config(str(ROOT / "configs"), "config.yaml")
        keys = _prepare_subset(study, output, cfg)
        plan_path.write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8")
    if len(keys) != MOLECULES or len(set(keys)) != MOLECULES:
        raise ValueError("固定训练子集必须包含 64 个不同分子")
    print(f"微型过拟合：{MOLECULES} 个分子，batch={BATCH_SIZE}，每组 {UPDATES} 次更新；目录 {output}", flush=True)
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    env["OMP_NUM_THREADS"] = "1"
    data = output / "data"
    annotation = data / "train_annotation.jsonl.gz"
    references = data / "train_references.json.gz"
    inputs = data / "train_inputs_8.jsonl.gz"
    for arm in ARMS:
        directory = output / arm
        latest = directory / "latest.pt"
        completed = int(torch.load(latest, map_location="cpu").get("global_step", 0)) if latest.is_file() else 0
        if completed < UPDATES:
            command = [sys.executable, "-m", "src.train", "--config", str(ROOT / "configs/config.yaml"),
                       "--train-annotations", str(annotation), "--val-annotations", str(annotation),
                       "--train-references", str(references),
                       "--global-spectrum-encoder-checkpoint", str(encoder),
                       "--seed", str(args.seed), "--epochs", str(EPOCHS),
                       "--batch-size", str(BATCH_SIZE), "--loader-workers", "0",
                       "--prior-workers", "4", "--checkpoint-every-steps", "1000",
                       "--max-val-batches", "1", "--ablation", arm, "--run-dir", str(directory),
                       "--set", "model.timesteps=500", "general.device=cuda",
                       "model.fragment_local_bond_chunk=16", "model.fragment_local_bond_checkpoint=false",
                       "train.save_interval=25"]
            if latest.is_file():
                command.extend(("--resume", str(latest)))
            _run(command, env)
        final = torch.load(latest, map_location="cpu")
        if int(final.get("global_step", 0)) != UPDATES:
            raise ValueError(f"{arm} 更新数不是 {UPDATES}：{final.get('global_step')}")
        for step in MILESTONES:
            epoch = step // (MOLECULES // BATCH_SIZE)
            checkpoint = directory / f"checkpoint_epoch{epoch}.pt"
            if not checkpoint.is_file():
                raise FileNotFoundError(f"缺少第 {step} 次更新的检查点：{checkpoint}")
            inference = directory / f"train8_step{step}.json"
            if inference.is_file():
                continue
            command = [sys.executable, "-m", "src.sample", "--config", str(directory / "run_config.yaml"),
                       "--checkpoint", str(checkpoint), "--samples", str(inputs),
                       "--reference-file", str(references), "--output", str(inference),
                       "--device", "cuda", "--seed", str(args.seed),
                       "--samples-per-input", "1", "--final-step-attempts", "8", "--max-samples", "8"]
            if Path(str(inference) + ".state.json").is_file():
                command.append("--resume")
            _run(command, env)

    # Counterfactual inference uses the same full checkpoint and inputs, but
    # bypasses the fragment edge correction for the entire reverse chain.
    full_dir = output / "full"
    for step in MILESTONES:
        epoch = step // (MOLECULES // BATCH_SIZE)
        inference = full_dir / f"train8_step{step}_no_correction.json"
        if inference.is_file():
            continue
        command = [sys.executable, "-m", "src.sample", "--config", str(full_dir / "run_config.yaml"),
                   "--checkpoint", str(full_dir / f"checkpoint_epoch{epoch}.pt"),
                   "--samples", str(inputs), "--reference-file", str(references),
                   "--output", str(inference), "--device", "cuda", "--seed", str(args.seed),
                   "--samples-per-input", "1", "--final-step-attempts", "8",
                   "--max-samples", "8", "--set", "model.guidance=none"]
        if Path(str(inference) + ".state.json").is_file():
            command.append("--resume")
        _run(command, env)
    for step in MILESTONES:
        epoch = step // (MOLECULES // BATCH_SIZE)
        inference = full_dir / f"train8_step{step}_valence_only.json"
        if inference.is_file():
            continue
        command = [sys.executable, "-m", "src.sample", "--config", str(full_dir / "run_config.yaml"),
                   "--checkpoint", str(full_dir / f"checkpoint_epoch{epoch}.pt"),
                   "--samples", str(inputs), "--reference-file", str(references),
                   "--output", str(inference), "--device", "cuda", "--seed", str(args.seed),
                   "--samples-per-input", "1", "--final-step-attempts", "8",
                   "--max-samples", "8", "--set", "model.lambda0=0"]
        if Path(str(inference) + ".state.json").is_file():
            command.append("--resume")
        _run(command, env)
    diagnostic = output / "diagnostics"
    diagnostic.mkdir(parents=True, exist_ok=True)
    for step in MILESTONES:
        epoch = step // (MOLECULES // BATCH_SIZE)
        ranking = diagnostic / f"bond_ranking_step{step}.json"
        if not ranking.is_file():
            _run([sys.executable, "-m", "src.evaluate_bond_ranking", "--study-dir", str(output),
                  "--annotation", str(annotation),
                  "--global-checkpoint", str(output / "global_only" / f"checkpoint_epoch{epoch}.pt"),
                  "--full-checkpoint", str(output / "full" / f"checkpoint_epoch{epoch}.pt"),
                  "--gpu", "0", "--seed", str(args.seed), "--draws", "1",
                  "--max-molecules", str(MOLECULES), "--output", str(ranking)], env)
        components = diagnostic / f"components_step{step}.json"
        if not components.is_file():
            _run([sys.executable, "-m", "src.evaluate_bond_ranking", "--study-dir", str(output),
                  "--annotation", str(annotation),
                  "--global-checkpoint", str(output / "global_only" / f"checkpoint_epoch{epoch}.pt"),
                  "--full-checkpoint", str(output / "full" / f"checkpoint_epoch{epoch}.pt"),
                  "--gpu", "0", "--seed", str(args.seed), "--draws", "1",
                  "--max-molecules", str(MOLECULES), "--include-components",
                  "--output", str(components)], env)
        guidance = diagnostic / f"guidance_step{step}.json"
        if not guidance.is_file():
            _run([sys.executable, "-m", "src.evaluate_bond_ranking", "--study-dir", str(output),
                  "--annotation", str(annotation),
                  "--global-checkpoint", str(output / "global_only" / f"checkpoint_epoch{epoch}.pt"),
                  "--full-checkpoint", str(output / "full" / f"checkpoint_epoch{epoch}.pt"),
                  "--gpu", "0", "--seed", str(args.seed), "--draws", "1",
                  "--max-molecules", str(MOLECULES), "--decompose-guidance",
                  "--output", str(guidance)], env)
    report = {"protocol": "train_set_memorization_only; train_equals_validation",
              "plan": plan, "molecules": keys, "milestones": {}}
    for step in MILESTONES:
        rank = json.loads((diagnostic / f"bond_ranking_step{step}.json").read_text(encoding="utf-8"))
        report["milestones"][str(step)] = {
            "bond_ranking": rank["summary"],
            "components": json.loads((diagnostic / f"components_step{step}.json").read_text(
                encoding="utf-8"))["components"],
            "guidance_decomposition": json.loads((diagnostic / f"guidance_step{step}.json").read_text(
                encoding="utf-8"))["components"],
            "training": {arm: _training_metrics(output / arm / "train.log", step // 4)
                         for arm in ARMS},
            "inference": {arm: json.loads((output / arm / f"train8_step{step}.json").read_text(
                encoding="utf-8"))["metrics"] for arm in ARMS},
            "full_no_correction_inference": json.loads((full_dir / f"train8_step{step}_no_correction.json").read_text(
                encoding="utf-8"))["metrics"],
            "full_valence_only_inference": json.loads((full_dir / f"train8_step{step}_valence_only.json").read_text(
                encoding="utf-8"))["metrics"],
        }
    path = output / "summary.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"过拟合实验完成，结果：{path}", flush=True)
    for step in MILESTONES:
        result = report["milestones"][str(step)]
        losses = result["training"]
        print(f"step={step} train/L_diff: global={losses['global_only']['train/L_diff']:.4f} "
              f"full={losses['full']['train/L_diff']:.4f}", flush=True)
        for t, components in result["components"].items():
            print(f"  t={t} AP: noisy={components['noisy_input']['average_precision']:.4f} "
                  f"global={components['global_only']['average_precision']:.4f} "
                  f"full_base={components['full_base']['average_precision']:.4f} "
                  f"full_guided={components['full']['average_precision']:.4f}", flush=True)
        for t, variants in result["guidance_decomposition"].items():
            print(f"  t={t} 修正拆解 AP: base={variants['full_base']['average_precision']:.4f} "
                  f"仅学习修正={variants['full_delta_only']['average_precision']:.4f} "
                  f"仅价态投影={variants['full_valence_only']['average_precision']:.4f} "
                  f"两者共同={variants['full']['average_precision']:.4f}", flush=True)
        guided = result["inference"]["full"]
        bypass = result["full_no_correction_inference"]
        valence = result["full_valence_only_inference"]
        print(f"  full 训练样本生成: 原修正 validity={guided['validity']:.3f} "
              f"formula={guided['formula_match']:.3f}; 关闭修正 validity={bypass['validity']:.3f} "
              f"formula={bypass['formula_match']:.3f}; 仅价态投影 validity={valence['validity']:.3f} "
              f"formula={valence['formula_match']:.3f}", flush=True)


if __name__ == "__main__":
    main()
