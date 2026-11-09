"""Trace where the input-edge residual changes a free-running reverse chain."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from tqdm.auto import tqdm

from src.diagnose_edge_collapse import graph_stats, probability_stats
from src.diffusion.noise_schedule import build_edge_transition
from src.evaluate_bond_ranking import DEFAULT_STUDY, _file_state, _load_model
from src.sample import collate_inference, load_inference_samples, sample_molecules
from src.utils import set_seed


STEPS = (500, 250, 100, 50, 10, 5, 1)


def _valence_stats(edges: torch.Tensor, X: torch.Tensor, model) -> dict[str, float]:
    classes = edges.argmax(-1).long()
    order = model.bond_order.to(edges.device)[classes]
    degree = order.sum(-1)
    limits = (X.float() * model.max_valence.to(X.device)).sum(-1)
    excess = (degree - limits).clamp_min(0)
    return {"overvalent_atoms": float((excess > 1e-5).sum().item()),
            "valence_excess": float(excess.sum().item()),
            "max_bond_order_degree": float(degree.max().item())}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-dir", type=Path, default=DEFAULT_STUDY)
    parser.add_argument("--gpu", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-samples", type=int, default=8)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.gpu < 0 or args.max_samples < 1:
        parser.error("--gpu 必须非负，--max-samples 必须为正数")
    if not torch.cuda.is_available() or args.gpu >= torch.cuda.device_count():
        raise RuntimeError(f"GPU {args.gpu} 不可用")
    study = args.study_dir.resolve()
    inputs = study / "data/validation_inputs.jsonl.gz"
    arms = {"original": study / "full", "residual": study / "full_edge_residual"}
    output = (args.output or study / "diagnostics/edge_residual_chain.json").resolve()
    signature = {"inputs": _file_state(inputs), "models": {
        name: {"checkpoint": _file_state(arm / "latest.pt"),
               "config": _file_state(arm / "run_config.yaml")}
        for name, arm in arms.items()}, "seed": args.seed,
        "max_samples": args.max_samples, "trace_steps": STEPS}
    if output.is_file():
        existing = json.loads(output.read_text(encoding="utf-8"))
        if existing.get("signature") != json.loads(json.dumps(signature)):
            raise ValueError("已有结果对应另一组输入，请指定新的 --output")
        print(f"复用已有反向链诊断: {output}", flush=True)
        return
    device = torch.device(f"cuda:{args.gpu}")
    configs, models = {}, {}
    for name, arm in arms.items():
        configs[name], models[name] = _load_model(arm, arm / "latest.pt", device)
        if str(configs[name].model.ablation) != "full":
            raise ValueError(f"{name} 不是 full 消融模型")
    if bool(configs["original"].model.get("edge_input_residual", False)):
        raise ValueError("原模型意外启用了输入边残差")
    if not bool(configs["residual"].model.get("edge_input_residual", False)):
        raise ValueError("残差模型未启用输入边残差")
    if not torch.allclose(models["original"].marginals, models["residual"].marginals):
        raise ValueError("两组键类别先验不同")
    if any(int(cfg.model.timesteps) < max(STEPS) for cfg in configs.values()):
        raise ValueError("模型扩散步数不足以运行固定轨迹诊断")
    samples = load_inference_samples(str(inputs),
                                     int(configs["original"].dataset.max_peaks),
                                     args.max_samples,
                                     list(configs["original"].dataset.atom_types))
    if len(samples) != args.max_samples:
        raise ValueError("固定验证输入数量不足")
    rows = []
    with torch.inference_mode():
        for index, sample in enumerate(tqdm(samples, desc="残差反向链诊断", unit="spectrum")):
            row = {"input_index": index, "formula": sample["formula"]}
            for name, arm in arms.items():
                cfg, model = configs[name], models[name]
                set_seed((args.seed + (index + 1) * 1_000_003) % (2**32))
                batch, _, _ = collate_inference([sample], list(cfg.dataset.atom_types), device)
                X, S = batch["X"], batch["S"]
                node_mask, peak_mask = batch["node_mask"], batch["peak_mask"]
                n = batch["n_per_sample"][0]
                encoded = model.encode_condition(X, S, peak_mask, node_mask,
                                                 batch["conditions"])
                schedule, transition = build_edge_transition(
                    str(cfg.model.noise_schedule), int(cfg.model.timesteps), model.marginals)
                observed = {}

                def record(step: int, before: torch.Tensor, heads: dict,
                           after: torch.Tensor) -> None:
                    if step not in STEPS:
                        return
                    before_edges = before[0, :n, :n]
                    after_edges = after[0, :n, :n]
                    observed[str(step)] = {
                        "before": {**graph_stats(before_edges),
                                   **_valence_stats(before_edges, X[0, :n], model)},
                        "base": probability_stats(
                            heads["base_logits"][0, :n, :n].float().softmax(-1)),
                        "guided": probability_stats(heads["guided_probs"][0, :n, :n]),
                        "after": {**graph_stats(after_edges),
                                  **_valence_stats(after_edges, X[0, :n], model)},
                    }

                sample_molecules(model, schedule, transition, X, S, peak_mask, node_mask,
                                 cfg, conditions=batch["conditions"], encoded=encoded,
                                 trace_callback=record)
                if len(observed) != len(STEPS):
                    raise RuntimeError(f"{name} 缺少轨迹步骤")
                row[name] = observed
            rows.append(row)
    summary = {}
    for name in arms:
        summary[name] = {str(step): {section: {
            key: float(np.mean([row[name][str(step)][section][key] for row in rows]))
            for key in rows[0][name][str(step)][section]}
            for section in ("before", "base", "guided", "after")}
            for step in STEPS}
    report = {"protocol": "same_random_initialization_then_independent_reverse_chains",
              "signature": signature, "summary": summary, "per_spectrum": rows}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"反向链诊断: {output}", flush=True)
    for step in STEPS:
        old, new = (summary[name][str(step)] for name in arms)
        print(f"t={step}: 采样键数 {old['after']['bonds']:.1f} → {new['after']['bonds']:.1f}; "
              f"超价原子 {old['after']['overvalent_atoms']:.1f} → "
              f"{new['after']['overvalent_atoms']:.1f}; "
              f"连通分量 {old['after']['components']:.1f} → "
              f"{new['after']['components']:.1f}", flush=True)


if __name__ == "__main__":
    main()
