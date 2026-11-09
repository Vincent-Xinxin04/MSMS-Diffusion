"""Measure how much true-edge information remains in the forward-noised input."""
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
from src.evaluate_bond_ranking import DEFAULT_STUDY, _file_state, bond_metrics
from src.utils import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-dir", type=Path, default=DEFAULT_STUDY)
    parser.add_argument("--gpu", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-molecules", type=int, default=256)
    parser.add_argument("--draws", type=int, default=3)
    args = parser.parse_args()
    if args.max_molecules < 1 or args.draws < 1:
        parser.error("--max-molecules 和 --draws 必须为正数")
    study = args.study_dir.resolve()
    path = study / "diagnostics/noisy_input_baseline.json"
    annotation = study / "data/validation_annotation.jsonl.gz"
    cfg_path = study / "global_only/run_config.yaml"
    checkpoint_path = study / "global_only/latest.pt"
    signature = {"annotation": _file_state(annotation), "config": _file_state(cfg_path),
                 "checkpoint": _file_state(checkpoint_path), "seed": args.seed,
                 "draws": args.draws, "molecules": args.max_molecules}
    if path.exists():
        print(f"已有加噪输入基线：{path}", flush=True)
        report = json.loads(path.read_text(encoding="utf-8"))
        if report.get("signature") != signature:
            raise ValueError("已有基线的输入或参数不同；请检查输出文件后再运行")
        print(json.dumps(report["summary"], ensure_ascii=False, indent=2), flush=True)
        return
    if not torch.cuda.is_available() or not 0 <= args.gpu < torch.cuda.device_count():
        raise RuntimeError(f"GPU {args.gpu} 不可用")
    device = torch.device(f"cuda:{args.gpu}")
    cfg = load_config(str(cfg_path.parent), cfg_path.name)
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    marginals = checkpoint["model"]["marginals"].to(device)
    schedule, transition = build_edge_transition(
        str(cfg.model.noise_schedule), int(cfg.model.timesteps), marginals)
    steps = (50, 250, 500)
    if max(steps) > int(cfg.model.timesteps):
        raise ValueError("检查点的扩散步数少于诊断要求")
    dataset = FEGDiffAnnotationDataset(str(annotation), list(cfg.dataset.atom_types),
                                       num_bond_types=int(cfg.dataset.num_bond_types),
                                       max_peaks=int(cfg.dataset.max_peaks), shuffle=False)
    seen = set()
    results = {str(step): {metric: [] for metric in
                          ("average_precision", "top_m_recall", "degree_mae", "prevalence")}
               for step in steps}
    with torch.inference_mode(), tqdm(total=args.max_molecules, desc="加噪输入基线", unit="molecule") as bar:
        for record in dataset._iter_records(shard=False):
            key = str((record.get("original_record") or {}).get("inchikey") or "").strip().upper()
            if not key or key in seen:
                continue
            seen.add(key)
            sample = dataset._to_sample(record)
            if sample is None:
                raise ValueError(f"无法构造固定验证分子：{key}")
            batch = collate_fegdif_batch([sample])
            n = int(batch["num_atoms"][0])
            truth = batch["A"][0, :n, :n].argmax(-1).numpy()
            A, mask = batch["A"].to(device), batch["node_mask"].to(device)
            for step in steps:
                t_int = torch.tensor([step], device=device)
                alpha = schedule.get_alpha_bar_int(t_int)
                draws = []
                for draw in range(args.draws):
                    torch.manual_seed(args.seed + len(seen) * 100003 + step * 101 + draw)
                    noisy = apply_noise(A, alpha, transition, mask)
                    draws.append(bond_metrics(noisy[0, :n, :n].cpu().numpy(), truth))
                for metric in results[str(step)]:
                    results[str(step)][metric].append(float(np.mean([value[metric] for value in draws])))
            bar.update(1)
            if len(seen) >= args.max_molecules:
                break
    if len(seen) != args.max_molecules:
        raise ValueError(f"只有 {len(seen)} 个验证分子，少于请求的 {args.max_molecules}")
    summary = {step: {metric: float(np.mean(values)) for metric, values in metrics.items()}
               for step, metrics in results.items()}
    report = {"protocol": "same_forward_noise_as_paired_bond_ranking; no_model_predictions",
              "signature": signature, "seed": args.seed, "draws": args.draws,
              "molecules": len(seen), "summary": summary}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"加噪输入基线：{path}\n{json.dumps(summary, ensure_ascii=False, indent=2)}", flush=True)


if __name__ == "__main__":
    main()
