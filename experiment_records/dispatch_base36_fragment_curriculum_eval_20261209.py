#!/usr/bin/env python3
"""Persistent, validation-gated evaluation for the Dec 9 fragment curriculum.

This dispatcher waits without using GPUs while the registered training launcher
runs. It then performs the predeclared teacher-forced audit, paired validation
screens, and only reaches the locked test if the validation gates pass. Runtime
state and errors are written as JSON; no log files are created.
"""
from __future__ import annotations

import datetime as dt
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "checkpoints/decoder/base36_fragment_correction_curriculum_20261209/seed42"
EVAL = RUN / "evaluation"
TRAIN_STATUS = RUN / "launch_status.json"
DISPATCH_STATUS = EVAL / "dispatcher_status.json"
BASE_STAGE = ROOT / "checkpoints/archive/base36_17_49_66_immutable_20261130/joint36"
BASE_CKPT = BASE_STAGE / "checkpoint_epoch36.pt"
BASE_CKPT_SHA = "25150b8a3dd90bcd6a9c2e81e3690268403dec42249d0966181a0d5f7f5e41f9"
BASE_TEST_SAMPLES = ROOT / "checkpoints/decoder/base36_fragment_projected_pairs_matched_20261204/training/seed42/global_only/test_samples.json"
BASE_TEST_SHA = "60a10ead19bb4df27e494a0ffd3a2edc41200582010fa8459b23fd1f2792d24f"
DATA_DIR = ROOT / "data/Processed data/NIST20_third_subset"
VALIDATION_ANNOTATIONS = DATA_DIR / "annotation_data/validation_annotation.jsonl.gz"


def now_utc() -> str:
    return dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_status(stage: str, status: str, **details) -> None:
    EVAL.mkdir(parents=True, exist_ok=True)
    payload = {"stage": stage, "status": status, "updated_at_utc": now_utc(), **details}
    tmp = DISPATCH_STATUS.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, DISPATCH_STATUS)


def fail(stage: str, message: str, **details) -> None:
    write_status(stage, "failed", error=message[-6000:], **details)
    raise RuntimeError(message)


def run_parallel(commands: list[tuple[str, list[str], int | None]]) -> None:
    running = []
    for label, command, physical_gpu in commands:
        env = dict(os.environ)
        if physical_gpu is None:
            env.pop("CUDA_VISIBLE_DEVICES", None)
        else:
            env["CUDA_VISIBLE_DEVICES"] = str(physical_gpu)
        env["OMP_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        proc = subprocess.Popen(
            command, cwd=ROOT, env=env, stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE, text=True,
        )
        running.append((label, proc))
    failures = []
    for label, proc in running:
        _, stderr = proc.communicate()
        if proc.returncode:
            failures.append(
                f"{label} exited {proc.returncode}:\n{(stderr or '')[-6000:]}"
            )
    if failures:
        raise RuntimeError("\n\n".join(failures))


def wait_for_training(launcher_pid: int, poll_seconds: int) -> dict:
    while True:
        if not TRAIN_STATUS.is_file():
            write_status("waiting_for_training", "running", note="Waiting for training status file.")
            time.sleep(30)
            continue
        try:
            state = json.loads(TRAIN_STATUS.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            time.sleep(10)
            continue
        status, stage = state.get("status"), state.get("stage")
        if status == "failed":
            fail("training", f"Training launcher failed: {state}")
        if status == "completed" and stage == "joint_correction" and state.get("exit_code") == 0:
            return state
        pid = int(state.get("launcher_pid") or launcher_pid)
        if pid:
            try:
                os.kill(int(pid), 0)
            except (ProcessLookupError, ValueError):
                fail("training", f"Training launcher exited before a completed state: {state}")
            except PermissionError:
                pass
        write_status("waiting_for_training", "running", training_stage=stage,
                     last_checkpoint=state.get("checkpoint"),
                     last_training_status_update=state.get("updated_at_utc"))
        time.sleep(poll_seconds)


def verify_checkpoint() -> tuple[Path, Path, str]:
    stage = RUN / "joint_correction"
    checkpoint = stage / "last_epoch.pt"
    config = stage / "run_config.yaml"
    for path in (checkpoint, config, BASE_CKPT, BASE_STAGE / "run_config.yaml",
                 VALIDATION_ANNOTATIONS, BASE_TEST_SAMPLES):
        if not path.is_file():
            raise FileNotFoundError(path)
    base_hash = sha256(BASE_CKPT)
    if base_hash != BASE_CKPT_SHA:
        raise ValueError(f"Immutable Base36 hash mismatch: {base_hash}")
    if sha256(BASE_TEST_SAMPLES) != BASE_TEST_SHA:
        raise ValueError("Saved Base36 test sample hash mismatch")
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if int(payload.get("epoch", -1)) != 12 or int(payload.get("global_step", -1)) != 5424:
        raise ValueError(
            f"Unexpected final checkpoint metadata: epoch={payload.get('epoch')} "
            f"global_step={payload.get('global_step')}"
        )
    return checkpoint, config, sha256(checkpoint)


def run_teacher_forced(checkpoint: Path, config: Path) -> dict:
    out = EVAL / "validation_teacher_forced"
    out.mkdir(parents=True, exist_ok=True)
    commands = []
    for shard, gpu in enumerate((0, 1)):
        command = [
            sys.executable, "-m", "src.audit_fragment_correction",
            "--config", str(config), "--checkpoint", str(checkpoint),
            "--annotations", str(VALIDATION_ANNOTATIONS),
            "--output", str(out / f"shard{shard}.json"),
            "--shard-index", str(shard), "--num-shards", "2",
            "--max-samples", "876", "--timesteps", "300", "100", "20",
        ]
        commands.append((f"teacher_forced_shard{shard}", command, gpu))
    write_status("gate_1_teacher_forced", "running", checkpoint=str(checkpoint),
                 checkpoint_sha256=sha256(checkpoint), spectra=876, timesteps=[300, 100, 20])
    run_parallel(commands)
    per_step: dict[str, dict[int, dict]] = {str(t): {} for t in (300, 100, 20)}
    for shard in range(2):
        payload = json.loads((out / f"shard{shard}.json").read_text(encoding="utf-8"))
        for row in payload["per_spectrum"]:
            step, index = str(int(row["timestep"])), int(row["input_index"])
            if index in per_step[step]:
                raise ValueError(f"Duplicate audit spectrum/timestep: {index}/{step}")
            per_step[step][index] = row
    summary = {"protocol": "full 876-spectrum teacher-forced audit; labels used after forward only",
               "checkpoint": str(checkpoint), "checkpoint_sha256": sha256(checkpoint),
               "validation_annotations_sha256": sha256(VALIDATION_ANNOTATIONS),
               "timesteps": {}, "gate_thresholds": {
                   "all_three_timesteps_net_fixes_nonnegative": True,
                   "maximum_allowed_guided_minus_base_nll": 1e-4,
                   "paired_spectrum_bootstrap_replicates": 5000,
               }}
    gate_pass = True
    for step, rows in per_step.items():
        if len(rows) != 876:
            raise ValueError(f"Expected 876 audit spectra at timestep {step}, found {len(rows)}")
        fixed = sum(int(r["fixed"]) for r in rows.values())
        harmed = sum(int(r["harmed"]) for r in rows.values())
        net_by_spectrum = np.array([int(rows[i]["fixed"]) - int(rows[i]["harmed"])
                                    for i in sorted(rows)], dtype=np.int64)
        base_nll = np.average([r["base_nll_mean"] for r in rows.values()],
                              weights=[r["pairs"] for r in rows.values()])
        guided_nll = np.average([r["guided_nll_mean"] for r in rows.values()],
                                weights=[r["pairs"] for r in rows.values()])
        rng = np.random.default_rng(20261209 + int(step))
        draws = rng.integers(0, len(net_by_spectrum), size=(5000, len(net_by_spectrum)))
        bootstrap = net_by_spectrum[draws].mean(axis=1)
        ci = np.quantile(bootstrap, [0.025, 0.975]).tolist()
        net = fixed - harmed
        nll_delta = float(guided_nll - base_nll)
        row = {"spectra": len(rows), "fixed": fixed, "harmed": harmed,
               "net_fixes": net, "net_fixes_per_spectrum": float(net_by_spectrum.mean()),
               "paired_bootstrap_95pct": ci, "base_nll": float(base_nll),
               "guided_nll": float(guided_nll), "guided_minus_base_nll": nll_delta,
               "support_auc_mean_by_spectrum": (
                   float(np.mean([r["support_auc"] for r in rows.values()
                                  if r["support_auc"] is not None]))
                   if any(r["support_auc"] is not None for r in rows.values()) else None
               )}
        summary["timesteps"][step] = row
        gate_pass &= net >= 0 and nll_delta <= 1e-4
    summary["gate_pass"] = bool(gate_pass)
    out_summary = out / "summary.json"
    out_summary.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_status("gate_1_teacher_forced", "passed" if gate_pass else "stopped",
                 summary=str(out_summary), summary_sha256=sha256(out_summary),
                 timestep_results=summary["timesteps"],
                 decision="Proceed to paired generation screen" if gate_pass else
                          "Stop before generation: a timestep is net harmful or NLL regressed")
    if not gate_pass:
        raise SystemExit(0)
    return summary


def run_sampling_pair(checkpoint: Path, stage: Path, out_dir: Path, count: int,
                      mces: bool, workers: int) -> tuple[Path, Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    arms = [
        ("base36", BASE_STAGE, BASE_CKPT, 0),
        ("fragment_curriculum", stage, checkpoint, 1),
    ]
    commands = []
    for name, arm_stage, arm_ckpt, gpu in arms:
        output = out_dir / name
        command = [
            sys.executable, "-m", "src.run_top10_nist20",
            "--stage", str(arm_stage), "--checkpoint", str(arm_ckpt),
            "--data-dir", str(DATA_DIR), "--output-dir", str(output),
            "--gpus", str(gpu), "--split", "validation", "--seed", "42",
            "--samples-per-input", "100", "--final-step-attempts", "32",
            "--metric-workers", str(workers),
        ]
        if count < 876:
            command.extend(["--max-samples", str(count)])
        if not mces:
            command.append("--skip-mces")
        # run_top10_nist20 launches src.sample children that bind directly to
        # physical GPU IDs. Keep CUDA_VISIBLE_DEVICES unset in this CPU-only
        # orchestrator so its child mask is not accidentally remapped twice.
        commands.append((name, command, None))
    run_parallel(commands)
    control = out_dir / "base36" / "validation_top100.json"
    treatment = out_dir / "fragment_curriculum" / "validation_top100.json"
    audit = out_dir / "paired_candidate_audit.json"
    command = [sys.executable, "-m", "src.paired_candidate_audit",
               "--control", str(control), "--treatment", str(treatment), "--output", str(audit)]
    completed = subprocess.run(command, cwd=ROOT, stdout=subprocess.DEVNULL,
                               stderr=subprocess.PIPE, text=True)
    if completed.returncode:
        raise RuntimeError(f"paired audit failed: {(completed.stderr or '')[-6000:]}")
    return control, treatment, audit


def validation_gate(audit_path: Path, count: int, max_lost: int) -> tuple[bool, dict]:
    report = json.loads(audit_path.read_text(encoding="utf-8"))
    exact = report["exact"]
    pool = exact[f"top{report['candidate_budget']}"]
    topk_losses = {f"top{k}": len(exact[f"top{k}"]["lost_indices"]) for k in (1, 5, 10)}
    result = {
        "spectra": count,
        "candidate_pool_base36_hits": int(pool["control_hits"]),
        "candidate_pool_fragment_hits": int(pool["treatment_hits"]),
        "candidate_pool_gain": int(pool["treatment_hits"] - pool["control_hits"]),
        "topk_base36_hits": {f"top{k}": int(exact[f"top{k}"]["control_hits"]) for k in (1, 5, 10)},
        "topk_fragment_hits": {f"top{k}": int(exact[f"top{k}"]["treatment_hits"]) for k in (1, 5, 10)},
        "topk_losses": topk_losses,
        "maximum_allowed_topk_loss": max_lost,
    }
    passed = result["candidate_pool_gain"] > 0 and all(v <= max_lost for v in topk_losses.values())
    if count == 876:
        passed &= all(result["topk_fragment_hits"][f"top{k}"] >=
                      result["topk_base36_hits"][f"top{k}"] for k in (1, 5, 10))
        auxiliary_tolerance = 0.01
        result["auxiliary_metric_deltas"] = {}
        for name, values in report.get("metrics", {}).items():
            left, right = values.get("control"), values.get("treatment")
            if isinstance(left, (int, float)) and isinstance(right, (int, float)):
                delta = float(right - left)
                result["auxiliary_metric_deltas"][name] = delta
                if name in {"validity", "uniqueness", "formula_match", "Formula Consistency",
                            "Tanimoto@10", "Morgan_Tanimoto@10", "FGSim", "MRR@10"}:
                    passed &= delta >= -auxiliary_tolerance
        result["auxiliary_metric_max_allowed_regression"] = auxiliary_tolerance
    result["gate_pass"] = bool(passed)
    return bool(passed), result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-launcher-pid", type=int, required=True)
    parser.add_argument("--poll-seconds", type=int, default=30)
    args = parser.parse_args()
    if args.training_launcher_pid < 1 or args.poll_seconds < 5:
        parser.error("launcher PID must be positive and poll interval at least 5 seconds")
    EVAL.mkdir(parents=True, exist_ok=True)
    lock_path = EVAL / "dispatcher.lock"
    try:
        import fcntl
        lock = lock_path.open("w", encoding="utf-8")
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except (ImportError, BlockingIOError):
        raise SystemExit("An evaluation dispatcher already holds the lock")
    write_status("waiting_for_training", "running", note="No GPU work until curriculum training completes.")
    training_status = wait_for_training(args.training_launcher_pid, args.poll_seconds)
    checkpoint, config, checkpoint_sha = verify_checkpoint()
    write_status("training_checkpoint_verified", "completed",
                 checkpoint=str(checkpoint), checkpoint_sha256=checkpoint_sha,
                 training_status=training_status)

    run_teacher_forced(checkpoint, config)
    screen_dir = EVAL / "validation200_seed42_100cand32"
    write_status("gate_2_validation200", "running", spectra=200, candidates_per_spectrum=100,
                 final_step_attempts=32, condition_encoding="cached_single_condition_expanded")
    control, treatment, audit_path = run_sampling_pair(
        checkpoint, checkpoint.parent, screen_dir, count=200, mces=False, workers=4
    )
    gate2, result2 = validation_gate(audit_path, count=200, max_lost=2)
    write_status("gate_2_validation200", "passed" if gate2 else "stopped",
                 comparison=result2, base_output=str(control), fragment_output=str(treatment),
                 paired_audit=str(audit_path), paired_audit_sha256=sha256(audit_path))
    if not gate2:
        return

    full_dir = EVAL / "validation876_seed42_100cand32"
    write_status("gate_3_validation876", "running", spectra=876, candidates_per_spectrum=100,
                 final_step_attempts=32, MCES=True)
    control, treatment, audit_path = run_sampling_pair(
        checkpoint, checkpoint.parent, full_dir, count=876, mces=True, workers=7
    )
    gate3, result3 = validation_gate(audit_path, count=876, max_lost=9)
    write_status("gate_3_validation876", "passed" if gate3 else "stopped",
                 comparison=result3, base_output=str(control), fragment_output=str(treatment),
                 paired_audit=str(audit_path), paired_audit_sha256=sha256(audit_path))
    if not gate3:
        return

    test_dir = EVAL / "locked_test885_seed42_100cand32"
    test_dir.mkdir(parents=True, exist_ok=True)
    write_status("locked_test885", "running", spectra=885, candidates_per_spectrum=100,
                 final_step_attempts=32, MCES=True,
                 base36_reference_output=str(BASE_TEST_SAMPLES), base36_reference_sha256=BASE_TEST_SHA)
    command = [
        sys.executable, "-m", "src.run_top10_nist20",
        "--stage", str(checkpoint.parent), "--checkpoint", str(checkpoint),
        "--data-dir", str(DATA_DIR), "--output-dir", str(test_dir / "fragment_curriculum"),
        "--gpus", "0", "1", "--split", "test", "--seed", "42",
        "--samples-per-input", "100", "--final-step-attempts", "32",
        "--metric-workers", "7",
    ]
    completed = subprocess.run(command, cwd=ROOT, env=dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1"),
                               stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    if completed.returncode:
        fail("locked_test885", f"test evaluation failed: {(completed.stderr or '')[-6000:]}")
    test_output = test_dir / "fragment_curriculum" / "test_top100.json"
    test_audit = test_dir / "paired_candidate_audit.json"
    audit_cmd = [sys.executable, "-m", "src.paired_candidate_audit", "--control",
                 str(BASE_TEST_SAMPLES), "--treatment", str(test_output), "--output", str(test_audit)]
    audit_result = subprocess.run(audit_cmd, cwd=ROOT, stdout=subprocess.DEVNULL,
                                  stderr=subprocess.PIPE, text=True)
    if audit_result.returncode:
        fail("locked_test885", f"test paired audit failed: {(audit_result.stderr or '')[-6000:]}")
    metrics = json.loads(test_output.read_text(encoding="utf-8"))["metrics"]
    pair = json.loads(test_audit.read_text(encoding="utf-8"))
    write_status("locked_test885", "completed", checkpoint=str(checkpoint),
                 checkpoint_sha256=checkpoint_sha, test_output=str(test_output),
                 test_output_sha256=sha256(test_output), metrics=metrics,
                 paired_audit=str(test_audit), paired_audit_sha256=sha256(test_audit),
                 comparison=pair["exact"], denominator=885)


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception as exc:
        try:
            existing = json.loads(DISPATCH_STATUS.read_text(encoding="utf-8")) if DISPATCH_STATUS.exists() else {}
        except (OSError, json.JSONDecodeError):
            existing = {}
        if existing.get("status") != "failed":
            write_status("dispatcher", "failed", error=f"{type(exc).__name__}: {exc}")
        raise
