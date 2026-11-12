"""Paired post hoc comparison of saved guidance-strength samples; no sampling."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.experiment_report_nist20 import _mean, _paired_interval, _per_molecule


METRICS = (
    "raw_morgan_top5", "raw_validity", "connected_formula_at5",
    "formula_match_rate", "valence_failures_per_spectrum",
    "kekulize_failures_per_spectrum",
)


def _load_progress(output: Path, limit: int) -> tuple[list[dict], dict]:
    state_path = Path(str(output) + ".state.json")
    progress_path = Path(str(output) + ".progress.jsonl")
    if not output.is_file() or not state_path.is_file() or not progress_path.is_file():
        raise FileNotFoundError(f"缺少已完成的采样文件、状态或逐谱图记录: {output}")
    state = json.loads(state_path.read_text(encoding="utf-8"))["signature"]
    rows = []
    with progress_path.open("r", encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            record = json.loads(line)
            if len(rows) == limit:
                break
            expected_index = len(rows)
            if int(record["input_index"]) != expected_index:
                raise ValueError(f"{progress_path}: 期望 input_index={expected_index}")
            rows.append(record)
    if len(rows) != limit:
        raise ValueError(f"{progress_path}: 需要 {limit} 条谱图，实际 {len(rows)} 条")
    return rows, state


def _score_rows(raw_rows: list[dict]) -> list[dict]:
    scored, _ = _per_molecule(raw_rows)
    for raw, row in zip(raw_rows, scored):
        candidates = raw["sampled_candidates"]
        if not candidates:
            raise ValueError(f"谱图 {raw['input_index']} 没有候选")
        row["formula_match_rate"] = sum(bool(c.get("formula_match")) for c in candidates) / len(candidates)
        row["valence_failures_per_spectrum"] = sum(
            (c.get("decode_diagnostic") or {}).get("error_type") == "AtomValenceException"
            for c in candidates
        )
        row["kekulize_failures_per_spectrum"] = sum(
            (c.get("decode_diagnostic") or {}).get("error_type")
            in ("KekulizeException", "AtomKekulizeException") for c in candidates
        )
    return scored


def _paired(left: list[dict], right: list[dict], seed: int) -> dict:
    _validate_aligned(left, right)
    result = {}
    for metric in METRICS:
        if any(a[metric] is None or b[metric] is None for a, b in zip(left, right)):
            raise ValueError(f"配对指标缺失: {metric}")
        differences = [float(b[metric]) - float(a[metric]) for a, b in zip(left, right)]
        result[metric] = _paired_interval(differences, seed)
    deltas = [b["raw_morgan_top5"] - a["raw_morgan_top5"] for a, b in zip(left, right)]
    result["raw_morgan_top5_wins_losses_ties"] = {
        "wins": sum(delta > 1e-12 for delta in deltas),
        "losses": sum(delta < -1e-12 for delta in deltas),
        "ties": sum(abs(delta) <= 1e-12 for delta in deltas),
    }
    return result


def _validate_aligned(left: list[dict], right: list[dict]) -> None:
    if len(left) != len(right):
        raise ValueError("配对谱图数量不一致")
    for a, b in zip(left, right):
        if (a["input_index"], a["formula"], a["reference"]) != (
            b["input_index"], b["formula"], b["reference"]
        ):
            raise ValueError(f"谱图或参考结构未对齐: {a['input_index']} / {b['input_index']}")


def compare(run_dir: Path, seed: int = 42, limit: int = 128) -> dict:
    run_dir = Path(run_dir)
    full = run_dir / f"seed{seed}" / "full"
    paths = {
        "global_only": run_dir / f"seed{seed}" / "global_only" / "validation_samples.json",
        "no_fragment_correction": run_dir / f"seed{seed}" / "no_fragment_correction" / "validation_samples.json",
        "no_fragment_supervision": run_dir / f"seed{seed}" / "no_fragment_supervision" / "validation_samples.json",
        "lambda0": full / "lambda0_trace128.json",
        "lambda01": full / "lambda01_trace128.json",
        "lambda03": full / "lambda03_trace128.json",
        "lambda1": full / "validation_samples.json",
    }
    no_guidance = full / "guidance_none_trace128.json"
    if no_guidance.is_file():
        paths["guidance_none"] = no_guidance
    raw, signatures = {}, {}
    for name, path in paths.items():
        raw[name], signatures[name] = _load_progress(path, limit)
    baseline = signatures["global_only"]
    for name, signature in signatures.items():
        for key in ("samples", "seed", "samples_per_input", "final_step_attempts"):
            if signature.get(key) != baseline.get(key):
                raise ValueError(f"{name} 与 global_only 的采样设置不一致: {key}")
    full_names = ("lambda0", "lambda01", "lambda03", "lambda1", "guidance_none")
    for name in full_names:
        if name not in signatures:
            continue
        if signatures[name].get("checkpoint") != signatures["lambda0"].get("checkpoint"):
            raise ValueError(f"{name} 与 lambda0 使用了不同的检查点")
    scored = {name: _score_rows(rows) for name, rows in raw.items()}
    for name, rows in scored.items():
        _validate_aligned(scored["global_only"], rows)
    result = {
        "protocol": "same_first_validation_spectra_saved_candidates_paired_bootstrap",
        "seed": seed, "spectra": limit,
        "sources": {name: str(path) for name, path in paths.items()},
        "models": {
            name: {metric: _mean([float(row[metric]) for row in rows]) for metric in METRICS}
            for name, rows in scored.items()
        },
        "paired_vs_global_only": {
            name: _paired(scored["global_only"], rows, seed)
            for name, rows in scored.items() if name != "global_only"
        },
        "paired_vs_lambda0": {
            name: _paired(scored["lambda0"], scored[name], seed)
            for name in ("lambda01", "lambda03", "lambda1", "guidance_none")
            if name in scored
        },
    }
    output = run_dir / "reports" / "validation" / f"guidance_strength_seed{seed}_n{limit}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"配对报告: {output}", flush=True)
    for name, metrics in result["models"].items():
        print(f"{name}: Morgan@5={metrics['raw_morgan_top5']:.4f}, "
              f"validity={metrics['raw_validity']:.3f}, "
              f"valence_failures/spectrum={metrics['valence_failures_per_spectrum']:.2f}")
    for name in ("lambda0", "lambda01", "lambda03", "lambda1"):
        comparison = result["paired_vs_global_only"][name]["raw_morgan_top5"]
        print(f"{name} - global_only Morgan@5: {comparison['mean']:+.4f}, "
              f"95% CI={comparison['ci95']}")
    for name in ("no_fragment_correction", "no_fragment_supervision"):
        comparison = result["paired_vs_global_only"][name]["raw_morgan_top5"]
        print(f"{name} - global_only Morgan@5: {comparison['mean']:+.4f}, "
              f"95% CI={comparison['ci95']}")
    for name in ("lambda01", "lambda03", "lambda1"):
        comparison = result["paired_vs_lambda0"][name]["raw_morgan_top5"]
        print(f"{name} - lambda0 Morgan@5: {comparison['mean']:+.4f}, "
              f"95% CI={comparison['ci95']}")
    if "guidance_none" in scored:
        for reference in ("global_only", "lambda0"):
            paired = (result["paired_vs_global_only"]["guidance_none"]
                      if reference == "global_only" else result["paired_vs_lambda0"]["guidance_none"])
            comparison = paired["raw_morgan_top5"]
            print(f"guidance_none - {reference} Morgan@5: {comparison['mean']:+.4f}, "
                  f"95% CI={comparison['ci95']}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, default=128)
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit 必须大于 0")
    compare(args.run_dir, args.seed, args.limit)


if __name__ == "__main__":
    main()
