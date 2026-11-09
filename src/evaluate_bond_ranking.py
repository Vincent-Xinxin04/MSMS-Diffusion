"""Paired, teacher-forced bond-ranking diagnostic for an existing NIST20 study.

This reads the fixed validation subset and checkpoints; it never trains or
decodes a molecule. Ground-truth bonds define evaluation labels only.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from tqdm.auto import tqdm

from src.datasets.fegdif_dataset import FEGDiffAnnotationDataset, collate_fegdif_batch
from src.diffusion.diffusion_utils import apply_noise
from src.diffusion.noise_schedule import build_edge_transition
from src.models.diffusion_model import FEGDiffModel
from src.utils import load_checkpoint, load_config


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_STUDY = ROOT / "checkpoints/study_nist20_seed42_gpu2_3_4_5"
ARMS = ("global_only", "full")
METRICS = ("average_precision", "top_m_recall", "degree_mae", "prevalence", "random_top_m_recall")


def _file_state(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(path)
    stat = path.stat()
    return {"path": str(path.resolve()), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def average_precision(labels: np.ndarray, scores: np.ndarray) -> float:
    """Average precision with score ties handled as one threshold."""
    labels = np.asarray(labels, dtype=np.bool_)
    scores = np.asarray(scores, dtype=np.float64)
    positives = int(labels.sum())
    if not positives or not np.isfinite(scores).all():
        raise ValueError("AP 需要至少一个真实键和有限预测分数")
    order = np.argsort(-scores, kind="stable")
    sorted_scores, sorted_labels = scores[order], labels[order]
    ends = np.r_[np.flatnonzero(sorted_scores[1:] != sorted_scores[:-1]), len(scores) - 1]
    true_positives = np.cumsum(sorted_labels, dtype=np.int64)[ends]
    precision = true_positives / (ends + 1)
    recall_steps = np.diff(np.r_[0, true_positives]) / positives
    return float(np.sum(precision * recall_steps))


def bond_metrics(probabilities: np.ndarray, true_classes: np.ndarray) -> dict[str, float]:
    """Evaluate upper-triangle bond presence; M is used only inside this diagnostic."""
    n = true_classes.shape[0]
    if probabilities.shape[:2] != (n, n) or probabilities.shape[-1] < 2:
        raise ValueError("预测概率与真实邻接矩阵维度不一致")
    upper = np.triu_indices(n, k=1)
    labels = true_classes[upper] != 0
    scores = 1.0 - probabilities[upper][:, 0]
    m, pairs = int(labels.sum()), len(labels)
    if not m or not pairs:
        raise ValueError("分子没有可评估的真实键")
    top = np.argsort(-scores, kind="stable")[:m]
    expected_degree = (1.0 - probabilities[..., 0]).sum(axis=1) - (1.0 - probabilities[np.arange(n), np.arange(n), 0])
    true_degree = (true_classes != 0).sum(axis=1) - (true_classes[np.arange(n), np.arange(n)] != 0)
    return {
        "average_precision": average_precision(labels, scores),
        "top_m_recall": float(labels[top].sum() / m),
        "degree_mae": float(np.abs(expected_degree - true_degree).mean()),
        "prevalence": m / pairs,
        "random_top_m_recall": m / pairs,
        "true_bonds": m,
        "atom_pairs": pairs,
    }


def shuffled_edge_input(noisy: torch.Tensor, n: int) -> torch.Tensor:
    """Permute valid undirected edge labels while preserving their class counts."""
    result = noisy.clone()
    upper = torch.triu_indices(n, n, offset=1, device=noisy.device)
    values = noisy[0, upper[0], upper[1]].clone()
    values = values[torch.randperm(values.shape[0], device=noisy.device)]
    result[0, upper[0], upper[1]] = values
    result[0, upper[1], upper[0]] = values
    return result


def _input_control_summary(rows: list[dict], times: list[int]) -> dict:
    report = {}
    for step in times:
        step_report = {}
        for arm in ARMS:
            control_report = {}
            for name in ("original", "shuffled", "no_bond"):
                draws = [draw for row in rows
                         for draw in row["timesteps"][str(step)]["edge_input_control"][arm][name]]
                control_report[name] = {
                    metric: float(np.mean([draw[metric] for draw in draws]))
                    for metric in ("average_precision", "top_m_recall", "degree_mae",
                                   "mean_abs_bond_probability_shift", "changed_input_pair_fraction")
                }
            step_report[arm] = control_report
        report[str(step)] = step_report
    return report


def _load_model(arm: Path, checkpoint: Path, device: torch.device):
    cfg_path = arm / "run_config.yaml"
    cfg = load_config(str(cfg_path.parent), cfg_path.name)
    model = FEGDiffModel(cfg, torch.full((int(cfg.dataset.num_bond_types),),
                                        1.0 / int(cfg.dataset.num_bond_types)), device).to(device)
    load_checkpoint(model, str(checkpoint))
    model.eval()
    return cfg, model


def _summary(rows: list[dict], times: list[int], seed: int) -> dict:
    rng = np.random.default_rng(seed + 9137)
    summary = {"molecules": len(rows), "by_timestep": {}}
    for step in times:
        step_rows = [row["timesteps"][str(step)] for row in rows]
        report = {}
        for metric in METRICS:
            base = np.array([np.mean([draw[metric] for draw in item["global_only"]])
                             for item in step_rows], dtype=np.float64)
            full = np.array([np.mean([draw[metric] for draw in item["full"]])
                             for item in step_rows], dtype=np.float64)
            difference = full - base
            indices = rng.integers(0, len(rows), size=(1000, len(rows)))
            lo, hi = np.quantile(difference[indices].mean(axis=1), [0.025, 0.975])
            report[metric] = {
                "global_only": float(base.mean()), "full": float(full.mean()),
                "full_minus_global_only": float(difference.mean()),
                "paired_molecule_bootstrap_95pct": [float(lo), float(hi)],
            }
        summary["by_timestep"][str(step)] = report
    return summary


def _guidance_sweep_summary(
    rows: list[dict], times: list[int], lambda_values: list[float],
    valence_values: list[float], seed: int,
) -> dict:
    """Summarize paired full-model guidance variants against its uncorrected logits."""
    report = {}
    metrics = ("average_precision", "top_m_recall", "degree_mae")
    for step in times:
        step_rows = [row["timesteps"][str(step)] for row in rows]
        step_report = {}
        for lambda0 in lambda_values:
            for valence_weight in valence_values:
                name = f"lambda0={lambda0:.12g};valence_weight={valence_weight:.12g}"
                variant_rows = [item["guidance_sweep"][name] for item in step_rows]
                setting_report = {}
                for metric_index, metric in enumerate(metrics):
                    variant = np.asarray([
                        np.mean([draw[metric] for draw in draws])
                        for draws in variant_rows
                    ], dtype=np.float64)
                    base = np.asarray([
                        np.mean([draw[metric] for draw in item["full_base"]])
                        for item in step_rows
                    ], dtype=np.float64)
                    difference = variant - base
                    rng = np.random.default_rng(
                        seed + step * 1009 + metric_index * 101 +
                        int(round(lambda0 * 1_000_000)) +
                        int(round(valence_weight * 10_000_000))
                    )
                    indices = rng.integers(0, len(rows), size=(1000, len(rows)))
                    lo, hi = np.quantile(difference[indices].mean(axis=1), [0.025, 0.975])
                    setting_report[metric] = {
                        "base": float(base.mean()),
                        "corrected": float(variant.mean()),
                        "corrected_minus_base": float(difference.mean()),
                        "paired_molecule_bootstrap_95pct": [float(lo), float(hi)],
                    }
                step_report[name] = setting_report
        report[str(step)] = step_report
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-dir", type=Path, default=DEFAULT_STUDY)
    parser.add_argument("--annotation", type=Path, help="固定 JSONL 注释；默认 study 验证子集")
    parser.add_argument("--global-checkpoint", type=Path, help="global_only 检查点；默认 latest.pt")
    parser.add_argument("--full-checkpoint", type=Path, help="full 检查点；默认 latest.pt")
    parser.add_argument("--full-config-dir", type=Path,
                        help="full 检查点对应的 run_config.yaml 所在目录；默认 study/full")
    parser.add_argument("--gpu", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--timesteps", nargs="+", type=int, default=[50, 250, 500])
    parser.add_argument("--draws", type=int, default=3)
    parser.add_argument("--max-molecules", type=int, default=256)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--include-components", action="store_true",
                        help="额外记录加噪输入和 full 修正前的键排名")
    parser.add_argument("--decompose-guidance", action="store_true",
                        help="进一步单独评估 full 的学习修正与价态投影")
    parser.add_argument("--edge-input-control", action="store_true",
                        help="固定时间步和条件，将加噪边打乱或置为全无键，检查基础头是否响应输入边")
    parser.add_argument("--lambda0-values", nargs="+", type=float,
                        help="可选：同一加噪图上扫描 full 修正强度，例如 0 0.1 0.25 0.5 1")
    parser.add_argument("--valence-weight-values", nargs="+", type=float,
                        help="可选：与 --lambda0-values 做笛卡尔积，扫描软价态权重")
    args = parser.parse_args()
    if (args.lambda0_values is None) != (args.valence_weight_values is None):
        parser.error("--lambda0-values 和 --valence-weight-values 必须同时提供")
    if args.lambda0_values is not None:
        values = args.lambda0_values + args.valence_weight_values
        if any(not np.isfinite(value) or value < 0 for value in values):
            parser.error("修正强度和价态权重必须是非负有限数")
        args.include_components = True
    if args.decompose_guidance:
        args.include_components = True
    if args.draws < 1 or args.max_molecules < 1 or args.gpu < 0:
        parser.error("--draws、--max-molecules 必须为正数，--gpu 不得为负数")
    study = args.study_dir.resolve()
    annotation = (args.annotation or study / "data/validation_annotation.jsonl.gz").resolve()
    checkpoints = {
        "global_only": (args.global_checkpoint or study / "global_only/latest.pt").resolve(),
        "full": (args.full_checkpoint or study / "full/latest.pt").resolve(),
    }
    arm_dirs = {"global_only": study / "global_only",
                "full": (args.full_config_dir or study / "full").resolve()}
    configs = {arm: arm_dirs[arm] / "run_config.yaml" for arm in ARMS}
    signature = {"annotation": _file_state(annotation),
                 "checkpoints": {arm: _file_state(path) for arm, path in checkpoints.items()},
                 "configs": {arm: _file_state(path) for arm, path in configs.items()},
                 "seed": args.seed, "timesteps": args.timesteps, "draws": args.draws,
                 "max_molecules": args.max_molecules}
    if args.include_components:
        signature["include_components"] = True
    if args.decompose_guidance:
        signature["decompose_guidance"] = True
    if args.edge_input_control:
        signature["edge_input_control"] = True
    if args.lambda0_values is not None:
        signature["guidance_sweep"] = {
            "lambda0_values": args.lambda0_values,
            "valence_weight_values": args.valence_weight_values,
        }
    output = (args.output or study / "diagnostics/bond_ranking.json").resolve()
    progress = output.with_name(output.name + ".progress.jsonl")
    state_path = output.with_name(output.name + ".state.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    if state_path.exists():
        if json.loads(state_path.read_text(encoding="utf-8")) != signature:
            raise ValueError(f"已有诊断的输入或参数不同，请指定新的 --output: {output}")
    else:
        if progress.exists() or output.exists():
            raise ValueError(f"输出目录已有未登记的诊断文件，请指定新的 --output: {output}")
        state_path.write_text(json.dumps(signature, ensure_ascii=False, indent=2), encoding="utf-8")
    rows = [json.loads(line) for line in progress.read_text(encoding="utf-8").splitlines() if line.strip()] if progress.exists() else []
    if len({row["inchikey"] for row in rows}) != len(rows):
        raise ValueError("诊断进度包含重复分子")
    if not torch.cuda.is_available() or args.gpu >= torch.cuda.device_count():
        raise RuntimeError(f"GPU {args.gpu} 不可用；请在服务器上选择可见 GPU")
    device = torch.device(f"cuda:{args.gpu}")
    cfgs, models = {}, {}
    for arm in ARMS:
        cfgs[arm], models[arm] = _load_model(arm_dirs[arm], checkpoints[arm], device)
        if str(cfgs[arm].model.ablation) != arm:
            raise ValueError(f"{arm} 检查点配置的消融模式不一致")
    cfg = cfgs["global_only"]
    if any(int(cfgs[arm].model.timesteps) != int(cfg.model.timesteps)
           or str(cfgs[arm].model.noise_schedule) != str(cfg.model.noise_schedule)
           for arm in ARMS):
        raise ValueError("两组模型的扩散时间设置不同")
    if not torch.allclose(models["global_only"].marginals, models["full"].marginals):
        raise ValueError("两组模型的键类别先验不同，无法使用相同加噪图配对比较")
    if any(step < 1 or step > int(cfg.model.timesteps) for step in args.timesteps):
        parser.error(f"--timesteps 必须在 1 到 {cfg.model.timesteps} 之间")
    schedule, transition = build_edge_transition(str(cfg.model.noise_schedule),
                                                  int(cfg.model.timesteps), models["global_only"].marginals)
    dataset = FEGDiffAnnotationDataset(str(annotation), list(cfg.dataset.atom_types),
                                       num_bond_types=int(cfg.dataset.num_bond_types),
                                       max_peaks=int(cfg.dataset.max_peaks), shuffle=False)
    seen = set()
    with torch.inference_mode(), tqdm(total=args.max_molecules, initial=len(rows),
                                      desc="真实键排名诊断", unit="molecule") as bar:
        for record in dataset._iter_records(shard=False):
            if len(rows) >= args.max_molecules:
                break
            key = str((record.get("original_record") or {}).get("inchikey") or "").strip().upper()
            if not key or key in seen:
                continue
            seen.add(key)
            if len(seen) <= len(rows):
                if rows[len(seen) - 1]["inchikey"] != key:
                    raise ValueError("已有诊断进度与固定验证子集的分子顺序不同")
                continue
            sample = dataset._to_sample(record)
            if sample is None:
                raise ValueError(f"固定验证分子无法构造图/谱图: {key}")
            batch = collate_fegdif_batch([sample])
            batch = {name: tensor.to(device) if torch.is_tensor(tensor) else tensor
                     for name, tensor in batch.items()}
            conditions = {name: tensor.to(device) for name, tensor in batch["conditions"].items()}
            X, A, S = batch["X"], batch["A"], batch["S"]
            node_mask, peak_mask = batch["node_mask"], batch["peak_mask"]
            n = int(batch["num_atoms"][0])
            truth = A[0, :n, :n].argmax(-1).cpu().numpy()
            encoded = {arm: model.encode_condition(X, S, peak_mask, node_mask, conditions)
                       for arm, model in models.items()}
            result = {"inchikey": key, "sample_id": str(sample.get("sample_id")),
                      "timesteps": {}}
            for step in args.timesteps:
                t_int = torch.tensor([step], device=device)
                t = t_int.float() / int(cfg.model.timesteps)
                alpha = schedule.get_alpha_bar_int(t_int)
                step_result = {arm: [] for arm in ARMS}
                if args.include_components:
                    step_result.update(noisy_input=[], full_base=[])
                if args.decompose_guidance:
                    step_result.update(full_delta_only=[], full_valence_only=[])
                if args.edge_input_control:
                    step_result["edge_input_control"] = {
                        arm: {name: [] for name in ("original", "shuffled", "no_bond")}
                        for arm in ARMS
                    }
                if args.lambda0_values is not None:
                    step_result["guidance_sweep"] = {
                        f"lambda0={lambda0:.12g};valence_weight={valence_weight:.12g}": []
                        for lambda0 in args.lambda0_values
                        for valence_weight in args.valence_weight_values
                    }
                for draw in range(args.draws):
                    torch.manual_seed(args.seed + len(seen) * 100003 + step * 101 + draw)
                    noisy = apply_noise(A, alpha, transition, node_mask)
                    if args.edge_input_control:
                        shuffled = shuffled_edge_input(noisy, n)
                        no_bond = torch.zeros_like(noisy)
                        no_bond[..., 0] = 1
                    if args.include_components:
                        step_result["noisy_input"].append(bond_metrics(
                            noisy[0, :n, :n].float().cpu().numpy(), truth))
                    for arm, model in models.items():
                        output_heads = model.denoise(X, noisy, node_mask, t, encoded[arm])
                        if args.edge_input_control:
                            controls = step_result["edge_input_control"][arm]
                            original_base = output_heads["base_logits"].float().softmax(-1)
                            upper = torch.triu_indices(n, n, offset=1, device=device)
                            original_bond_probs = 1 - original_base[0, upper[0], upper[1], 0]
                            original_edge_classes = noisy[0, upper[0], upper[1]].argmax(-1)
                            for name, edge_input in (("original", noisy),
                                                     ("shuffled", shuffled),
                                                     ("no_bond", no_bond)):
                                heads = (output_heads if name == "original" else
                                         model.denoise(X, edge_input, node_mask, t, encoded[arm]))
                                base_probs = heads["base_logits"].float().softmax(-1)
                                metrics = bond_metrics(base_probs[0, :n, :n].cpu().numpy(), truth)
                                bond_probs = 1 - base_probs[0, upper[0], upper[1], 0]
                                metrics["mean_abs_bond_probability_shift"] = float(
                                    (bond_probs - original_bond_probs).abs().mean().item())
                                metrics["changed_input_pair_fraction"] = float((
                                    edge_input[0, upper[0], upper[1]].argmax(-1)
                                    != original_edge_classes).float().mean().item())
                                controls[name].append(metrics)
                        probabilities = output_heads["guided_probs"]
                        step_result[arm].append(bond_metrics(
                            probabilities[0, :n, :n].float().cpu().numpy(), truth))
                        if args.include_components and arm == "full":
                            base = output_heads["base_logits"].float().softmax(-1)
                            step_result["full_base"].append(bond_metrics(
                                base[0, :n, :n].cpu().numpy(), truth))
                        if args.decompose_guidance and arm == "full":
                            for variant, parameter in (("full_delta_only", "fragment_valence_weight"),
                                                       ("full_valence_only", "lambda0")):
                                original = model.cfg[parameter]
                                model.cfg[parameter] = 0.0
                                try:
                                    _, variant_probs, _ = model._correct_edge_distribution(
                                        output_heads["base_logits"], output_heads["parent_nodes"],
                                        node_mask, t, output_heads["fragment_graph"])
                                finally:
                                    model.cfg[parameter] = original
                                step_result[variant].append(bond_metrics(
                                    variant_probs[0, :n, :n].float().cpu().numpy(), truth))
                        if args.lambda0_values is not None and arm == "full":
                            original_lambda0 = model.cfg["lambda0"]
                            original_valence_weight = model.cfg["fragment_valence_weight"]
                            try:
                                for lambda0 in args.lambda0_values:
                                    for valence_weight in args.valence_weight_values:
                                        model.cfg["lambda0"] = lambda0
                                        model.cfg["fragment_valence_weight"] = valence_weight
                                        _, variant_probs, _ = model._correct_edge_distribution(
                                            output_heads["base_logits"],
                                            output_heads["parent_nodes"], node_mask, t,
                                            output_heads["fragment_graph"],
                                        )
                                        name = (f"lambda0={lambda0:.12g};"
                                                f"valence_weight={valence_weight:.12g}")
                                        step_result["guidance_sweep"][name].append(
                                            bond_metrics(
                                                variant_probs[0, :n, :n].float().cpu().numpy(),
                                                truth,
                                            )
                                        )
                            finally:
                                model.cfg["lambda0"] = original_lambda0
                                model.cfg["fragment_valence_weight"] = original_valence_weight
                result["timesteps"][str(step)] = step_result
            rows.append(result)
            with progress.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(result, ensure_ascii=False, allow_nan=False) + "\n")
            bar.update(1)
            if len(rows) >= args.max_molecules:
                break
    if len(rows) != args.max_molecules:
        raise ValueError(f"只有 {len(rows)} 个可评估验证分子，少于请求的 {args.max_molecules}")
    report = {"protocol": "teacher_forced_same_noisy_edges; one_spectrum_per_molecule; true_bond_count_only_for_diagnostic",
              "signature": signature, "summary": _summary(rows, args.timesteps, args.seed),
              "per_molecule_file": str(progress)}
    if args.include_components:
        report["components"] = {
            str(step): {
                name: {
                    metric: float(np.mean([
                        np.mean([draw[metric] for draw in row["timesteps"][str(step)][name]])
                        for row in rows
                    ])) for metric in ("average_precision", "top_m_recall", "degree_mae")
                } for name in (("noisy_input", "global_only", "full_base",
                                "full_delta_only", "full_valence_only", "full")
                               if args.decompose_guidance else
                               ("noisy_input", "global_only", "full_base", "full"))
            } for step in args.timesteps
        }
    if args.lambda0_values is not None:
        report["guidance_sweep"] = _guidance_sweep_summary(
            rows, args.timesteps, args.lambda0_values,
            args.valence_weight_values, args.seed,
        )
    if args.edge_input_control:
        report["edge_input_control"] = _input_control_summary(rows, args.timesteps)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(f"真实键排名诊断完成：{output}", flush=True)
    for step, metrics in report["summary"]["by_timestep"].items():
        ap = metrics["average_precision"]
        recall = metrics["top_m_recall"]
        print(f"t={step}: AP global={ap['global_only']:.4f} full={ap['full']:.4f} "
              f"差={ap['full_minus_global_only']:+.4f}; "
              f"Top-M global={recall['global_only']:.4f} full={recall['full']:.4f}", flush=True)
        if args.decompose_guidance:
            variants = report["components"][step]
            print(f"  full AP: base={variants['full_base']['average_precision']:.4f} "
                  f"仅学习修正={variants['full_delta_only']['average_precision']:.4f} "
                  f"仅价态投影={variants['full_valence_only']['average_precision']:.4f} "
                  f"两者共同={variants['full']['average_precision']:.4f}", flush=True)
        if args.lambda0_values is not None:
            for name, metrics in report["guidance_sweep"][step].items():
                ap = metrics["average_precision"]
                recall = metrics["top_m_recall"]
                degree = metrics["degree_mae"]
                print(
                    f"  {name}: AP={ap['corrected']:.4f} "
                    f"(相对基线 {ap['corrected_minus_base']:+.4f}), "
                    f"Top-M={recall['corrected']:.4f}, "
                    f"degree MAE={degree['corrected']:.4f}",
                    flush=True,
                )
        if args.edge_input_control:
            for arm, controls in report["edge_input_control"][step].items():
                print(f"  {arm} 基础头输入边对照 AP: 原始={controls['original']['average_precision']:.4f}, "
                      f"打乱={controls['shuffled']['average_precision']:.4f}, "
                      f"全无键={controls['no_bond']['average_precision']:.4f}; "
                      f"打乱后键概率平均变化={controls['shuffled']['mean_abs_bond_probability_shift']:.4f}, "
                      f"输入对改变比例={controls['shuffled']['changed_input_pair_fraction']:.3f}",
                      flush=True)


if __name__ == "__main__":
    main()
