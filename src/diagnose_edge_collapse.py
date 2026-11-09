"""Locate edge loss in existing NIST20 checkpoints without retraining."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from tqdm.auto import tqdm

from src.diffusion.noise_schedule import build_edge_transition
from src.evaluate_bond_ranking import ARMS, DEFAULT_STUDY, _file_state, _load_model
from src.sample import collate_inference, load_inference_samples, sample_molecules
from src.utils import set_seed


TRACE_STEPS = (500, 250, 50, 10, 5, 1)
TEACHER_STEPS = (50, 10, 5, 1)


def graph_stats(edges: torch.Tensor) -> dict[str, int]:
    """Count sampled bonds and connected components from one unpadded graph."""
    labels = edges.argmax(-1).detach().cpu().numpy()
    n = labels.shape[0]
    seen = set()
    component_count = 0
    isolated = 0
    for start in range(n):
        if start in seen:
            continue
        component_count += 1
        stack = [start]
        seen.add(start)
        size = 0
        while stack:
            i = stack.pop()
            size += 1
            for j in np.flatnonzero(labels[i]):
                j = int(j)
                if j not in seen:
                    seen.add(j)
                    stack.append(j)
        isolated += size == 1
    return {"bonds": int(np.count_nonzero(np.triu(labels, k=1))),
            "components": component_count, "isolated_atoms": isolated}


def probability_stats(probs: torch.Tensor) -> dict[str, float]:
    """Describe bond mass and hard decisions, without using reference bonds."""
    upper = torch.triu_indices(probs.shape[0], probs.shape[1], offset=1,
                               device=probs.device)
    pairs = probs[upper[0], upper[1]].float()
    if pairs.shape[0] == 0:
        return {"expected_bonds": 0.0, "argmax_bonds": 0,
                "max_bond_probability": 0.0}
    return {
        "expected_bonds": float((1 - pairs[:, 0]).sum().item()),
        "argmax_bonds": int((pairs.argmax(-1) != 0).sum().item()),
        "max_bond_probability": float((1 - pairs[:, 0]).max().item()),
    }


def _mean_trace(rows: list[dict]) -> dict:
    report = {}
    for arm in ARMS:
        report[arm] = {}
        for step in TRACE_STEPS:
            items = [row[arm][str(step)] for row in rows]
            report[arm][str(step)] = {
                section: {key: float(np.mean([item[section][key] for item in items]))
                          for key in items[0][section]}
                for section in ("before", "base", "guided", "after")
            }
        items = [row[arm]["retry_distribution"] for row in rows]
        report[arm]["retry_distribution"] = {
            key: float(np.mean([item[key] for item in items])) for key in items[0]
        }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-dir", type=Path, default=DEFAULT_STUDY)
    parser.add_argument("--gpu", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-samples", type=int, default=8)
    parser.add_argument("--teacher-molecules", type=int, default=64)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.max_samples < 1 or args.teacher_molecules < 1:
        parser.error("--max-samples 和 --teacher-molecules 必须为正数")
    if not torch.cuda.is_available() or args.gpu < 0 or args.gpu >= torch.cuda.device_count():
        raise RuntimeError(f"GPU {args.gpu} 不可用")

    study = args.study_dir.resolve()
    input_path = study / "data/validation_inputs.jsonl.gz"
    annotation = study / "data/validation_annotation.jsonl.gz"
    output = (args.output or study / "diagnostics/edge_collapse.json").resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    teacher_output = output.with_name(output.stem + "_teacher_forced.json")
    checkpoints = {arm: study / arm / "latest.pt" for arm in ARMS}
    configs = {arm: study / arm / "run_config.yaml" for arm in ARMS}
    signature = {
        "inputs": _file_state(input_path),
        "annotation": _file_state(annotation),
        "checkpoints": {arm: _file_state(path) for arm, path in checkpoints.items()},
        "configs": {arm: _file_state(path) for arm, path in configs.items()},
        "seed": args.seed, "max_samples": args.max_samples,
        "teacher_molecules": args.teacher_molecules,
        "trace_steps": TRACE_STEPS, "teacher_steps": TEACHER_STEPS,
    }
    if output.exists():
        previous = json.loads(output.read_text(encoding="utf-8"))
        if previous.get("signature") != json.loads(json.dumps(signature)):
            raise ValueError(f"结果文件对应另一组输入，请指定新的 --output: {output}")
        print(f"复用已有诊断: {output}", flush=True)
        return

    command = [sys.executable, "-m", "src.evaluate_bond_ranking",
               "--study-dir", str(study), "--annotation", str(annotation),
               "--gpu", str(args.gpu), "--seed", str(args.seed),
               "--timesteps", *(str(step) for step in TEACHER_STEPS),
               "--draws", "2", "--max-molecules", str(args.teacher_molecules),
               "--include-components", "--output", str(teacher_output)]
    subprocess.run(command, check=True)
    teacher = json.loads(teacher_output.read_text(encoding="utf-8"))

    device = torch.device(f"cuda:{args.gpu}")
    cfgs, models = {}, {}
    for arm in ARMS:
        cfgs[arm], models[arm] = _load_model(study / arm, checkpoints[arm], device)
        if str(cfgs[arm].model.ablation) != arm:
            raise ValueError(f"{arm} 检查点消融模式与目录不一致")
    if not torch.allclose(models[ARMS[0]].marginals, models[ARMS[1]].marginals):
        raise ValueError("两组边类别先验不同")
    if any(int(cfgs[arm].model.timesteps) != 500 for arm in ARMS):
        raise ValueError("当前诊断要求两个模型均为 500 步扩散")
    if (str(cfgs[ARMS[0]].model.noise_schedule) != str(cfgs[ARMS[1]].model.noise_schedule)
            or list(cfgs[ARMS[0]].dataset.atom_types) != list(cfgs[ARMS[1]].dataset.atom_types)):
        raise ValueError("两组噪声日程或原子词表不同")
    samples = load_inference_samples(str(input_path),
                                     int(cfgs[ARMS[0]].dataset.max_peaks),
                                     args.max_samples,
                                     list(cfgs[ARMS[0]].dataset.atom_types))
    if len(samples) != args.max_samples:
        raise ValueError("验证输入不足 --max-samples")

    rows = []
    with torch.inference_mode():
        for index, sample in enumerate(tqdm(samples, desc="反向链键诊断", unit="spectrum")):
            row = {"input_index": index, "formula": sample["formula"]}
            for arm in ARMS:
                cfg, model = cfgs[arm], models[arm]
                # Both arms start from the same marginal draw for this spectrum.
                set_seed((args.seed + (index + 1) * 1_000_003) % (2**32))
                batch, _, _ = collate_inference(
                    [sample], list(cfg.dataset.atom_types), device)
                X, S = batch["X"], batch["S"]
                node_mask, peak_mask = batch["node_mask"], batch["peak_mask"]
                n = batch["n_per_sample"][0]
                encoded = model.encode_condition(
                    X, S, peak_mask, node_mask, batch["conditions"])
                schedule, transition = build_edge_transition(
                    str(cfg.model.noise_schedule), int(cfg.model.timesteps), model.marginals)
                observed = {}

                def record(step: int, before: torch.Tensor, heads: dict,
                           after: torch.Tensor) -> None:
                    if step not in TRACE_STEPS:
                        return
                    observed[str(step)] = {
                        "before": graph_stats(before[0, :n, :n]),
                        "base": probability_stats(
                            heads["base_logits"][0, :n, :n].float().softmax(-1)),
                        "guided": probability_stats(heads["guided_probs"][0, :n, :n]),
                        "after": graph_stats(after[0, :n, :n]),
                    }

                edges = sample_molecules(
                    model, schedule, transition, X, S, peak_mask, node_mask, cfg,
                    conditions=batch["conditions"], encoded=encoded,
                    trace_callback=record,
                )
                if len(observed) != len(TRACE_STEPS):
                    raise RuntimeError(f"反向链缺少时间步: {arm}, spectrum={index}")
                final = model.denoise(X, edges, node_mask,
                                      torch.zeros(1, device=device), encoded)
                observed["retry_distribution"] = probability_stats(
                    final["guided_probs"][0, :n, :n])
                row[arm] = observed
            rows.append(row)

    report = {
        "protocol": "teacher_forced_low_noise_plus_free_running_reverse_chain; no_retraining",
        "signature": signature,
        "teacher_forced": teacher["components"],
        "reverse_chain": _mean_trace(rows),
        "per_spectrum": rows,
    }
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2,
                                 allow_nan=False), encoding="utf-8")
    print(f"诊断完成: {output}", flush=True)
    for step in TEACHER_STEPS:
        values = teacher["components"][str(step)]
        print(f"teacher t={step}: noisy AP={values['noisy_input']['average_precision']:.3f} "
              f"base AP={values['full_base']['average_precision']:.3f} "
              f"full AP={values['full']['average_precision']:.3f}", flush=True)
    for arm in ARMS:
        for step in TRACE_STEPS:
            item = report["reverse_chain"][arm][str(step)]
            print(f"{arm} t={step}: before components={item['before']['components']:.1f}, "
                  f"guided expected bonds={item['guided']['expected_bonds']:.1f}, "
                  f"argmax bonds={item['guided']['argmax_bonds']:.1f}, "
                  f"after bonds={item['after']['bonds']:.1f}, "
                  f"components={item['after']['components']:.1f}", flush=True)


if __name__ == "__main__":
    main()
