"""Wait for a fixed fragment-training endpoint, then run paired NIST20 test evaluation.

This dispatcher is intended to run detached beside a training job. It does not
select checkpoints from validation or test metrics: it verifies the predeclared
final epoch checkpoint, samples the immutable Base36 and final cascade models on
separate GPUs, can include an already-completed matched cascade control, and
writes structured state alongside the evaluation artifacts.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any


def now_local() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_state(path: Path, status: str, **details: Any) -> None:
    payload = {"status": status, "updated_at_local": now_local(), **details}
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def launcher_is_running(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    command_line = Path(f"/proc/{pid}/cmdline")
    if not command_line.is_file():
        return False
    try:
        command = command_line.read_bytes().replace(b"\0", b" ")
    except OSError:
        return False
    # torchrun's process title usually contains the wrapper executable name,
    # not ``torch.distributed.run``.  Accept both spellings so a live DDP
    # launcher is not mistaken for a completed training job.
    is_distributed_launcher = (
        b"torch.distributed.run" in command or b"torchrun" in command
    )
    return is_distributed_launcher and b"src.train" in command


def checkpoint_payload(path: Path) -> dict[str, Any]:
    import torch

    value = torch.load(path, map_location="cpu", weights_only=False)
    result = {
        key: value.get(key)
        for key in (
            "global_step",
            "epoch",
            "batch_in_epoch",
            "best_val",
            "best_epoch",
            "rng_checkpoint_scope",
        )
    }
    if isinstance(result.get("best_val"), float) and not math.isfinite(result["best_val"]):
        result["best_val"] = str(result["best_val"])
    return result


def completed_sample(
    path: Path | str,
    *,
    expected_candidates: int,
    checkpoint: Path,
    inputs: Path,
    references: Path,
    seed: int,
    candidates: int,
    final_attempts: int,
) -> bool:
    path = Path(path)
    if not path.is_file():
        return False
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        state = json.loads(Path(str(path) + ".state.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    signature = state.get("signature", {})
    paths_match = (
        signature.get("checkpoint", {}).get("path") == str(checkpoint.resolve())
        and signature.get("samples", {}).get("path") == str(inputs.resolve())
        and signature.get("references", {}).get("path") == str(references.resolve())
    )
    settings_match = (
        signature.get("seed") == seed
        and signature.get("samples_per_input") == candidates
        and signature.get("final_step_attempts") == final_attempts
        and signature.get("bond_presence_logit_bias") == 0.0
        and signature.get("require_connected") is True
        and signature.get("formula_guided_edge_repair") is False
        and signature.get("condition_encoding_mode") == "cached_single_condition_expanded"
    )
    metrics = payload.get("metrics", {})
    return (
        isinstance(payload.get("results"), list)
        and len(payload["results"]) == expected_candidates
        and isinstance(metrics, dict)
        and payload.get("condition_encoding_mode") == "cached_single_condition_expanded"
        and metrics.get("samples_per_input") == candidates
        and metrics.get("final_step_attempts_per_candidate") == final_attempts
        and metrics.get("sampled_candidate_count") == expected_candidates
        and paths_match
        and settings_match
    )


def sample_command(
    *,
    config: Path,
    checkpoint: Path,
    inputs: Path,
    references: Path,
    output: Path,
    seed: int,
    candidates: int,
    final_attempts: int,
    metric_workers: int,
    resume: bool,
) -> list[str]:
    command = [
        sys.executable,
        "-m",
        "src.sample",
        "--config",
        str(config),
        "--checkpoint",
        str(checkpoint),
        "--samples",
        str(inputs),
        "--reference-file",
        str(references),
        "--output",
        str(output),
        "--device",
        "cuda",
        "--seed",
        str(seed),
        "--samples-per-input",
        str(candidates),
        "--final-step-attempts",
        str(final_attempts),
        "--bond-presence-logit-bias",
        "0",
        "--require-connected",
        "--save-graphs",
        "--no-progress",
        "--metric-workers",
        str(metric_workers),
    ]
    if resume:
        command.append("--resume")
    return command


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--launcher-pid", type=int, required=True)
    parser.add_argument("--base-checkpoint", type=Path, required=True)
    parser.add_argument("--base-config", type=Path, required=True)
    parser.add_argument("--cascade-stage", type=Path, required=True)
    parser.add_argument(
        "--annotation-pairs-control-checkpoint", type=Path,
        help="Completed annotation_pairs control checkpoint for a matched report comparison.",
    )
    parser.add_argument(
        "--annotation-pairs-control-output", type=Path,
        help="Completed cached-mode sample JSON for the annotation_pairs control.",
    )
    parser.add_argument(
        "--annotation-pairs-control-sha256",
        help="Expected SHA-256 for the completed annotation_pairs control checkpoint.",
    )
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--references", type=Path, required=True)
    parser.add_argument("--expected-base-sha256", required=True)
    parser.add_argument("--expected-epochs", type=int, default=12)
    parser.add_argument("--expected-updates", type=int, default=5424)
    parser.add_argument("--spectra", type=int, default=885)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--candidates", type=int, default=100)
    parser.add_argument("--final-attempts", type=int, default=32)
    parser.add_argument("--base-gpu", type=int, default=0)
    parser.add_argument("--cascade-gpu", type=int, default=1)
    parser.add_argument(
        "--metric-workers", type=int, default=7,
        help="CPU workers per parallel sampler; default 7 uses 14 workers across two GPUs",
    )
    parser.add_argument("--poll-seconds", type=int, default=60)
    args = parser.parse_args()
    if args.metric_workers < 1:
        parser.error("--metric-workers must be positive")
    provided_control_args = (
        args.annotation_pairs_control_checkpoint,
        args.annotation_pairs_control_output,
        args.annotation_pairs_control_sha256,
    )
    if any(provided_control_args) and not all(provided_control_args):
        parser.error("all three annotation_pairs control arguments must be provided together")

    workspace = args.workspace.resolve()
    run_dir = args.run_dir.resolve()
    base_checkpoint = args.base_checkpoint.resolve()
    base_config = args.base_config.resolve()
    cascade_stage = args.cascade_stage.resolve()
    control_checkpoint = (
        args.annotation_pairs_control_checkpoint.resolve()
        if args.annotation_pairs_control_checkpoint else None
    )
    control_output = (
        args.annotation_pairs_control_output.resolve()
        if args.annotation_pairs_control_output else None
    )
    inputs = args.inputs.resolve()
    references = args.references.resolve()
    final_checkpoint = cascade_stage / "last_epoch.pt"
    state_path = run_dir / "post_training_evaluation_state.json"
    lock_path = run_dir / ".post_training_evaluation.lock"
    run_dir.mkdir(parents=True, exist_ok=True)
    lock_stream = lock_path.open("a+")
    try:
        fcntl.flock(lock_stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return 0

    existing_state: dict[str, Any] = {}
    if state_path.is_file():
        try:
            existing_state = json.loads(state_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            existing_state = {}
    if existing_state.get("status") == "complete":
        return 0

    write_state(
        state_path,
        "waiting_for_training",
        launcher_pid=args.launcher_pid,
        expected_epochs=args.expected_epochs,
        expected_updates=args.expected_updates,
        evaluation_protocol={
            "seed": args.seed,
            "spectra": args.spectra,
            "candidates_per_spectrum": args.candidates,
            "final_step_attempts": args.final_attempts,
            "connected_only": True,
            "formula_guided_repair": False,
            "bond_presence_logit_bias": 0.0,
            "condition_encoding_mode": "cached_single_condition_expanded",
            "compute_mces": True,
            "metric_workers_per_sampler": args.metric_workers,
        },
    )
    while launcher_is_running(args.launcher_pid):
        time.sleep(max(10, args.poll_seconds))

    if not base_checkpoint.is_file() or sha256(base_checkpoint) != args.expected_base_sha256:
        write_state(
            state_path,
            "failed_base_checkpoint_integrity",
            base_checkpoint=str(base_checkpoint),
            expected_sha256=args.expected_base_sha256,
        )
        return 2
    for required in (base_config, final_checkpoint, cascade_stage / "run_config.yaml", inputs, references):
        if not required.is_file():
            write_state(state_path, "failed_missing_artifact", missing_path=str(required))
            return 2

    try:
        final_payload = checkpoint_payload(final_checkpoint)
    except Exception as error:
        write_state(state_path, "failed_checkpoint_read", error=repr(error))
        return 2
    if (
        int(final_payload.get("epoch", -1)) < args.expected_epochs - 1
        or int(final_payload.get("global_step", -1)) < args.expected_updates
    ):
        write_state(
            state_path,
            "failed_training_endpoint",
            final_checkpoint=str(final_checkpoint),
            checkpoint_payload=final_payload,
            expected_epoch_at_least=args.expected_epochs - 1,
            expected_global_step_at_least=args.expected_updates,
        )
        return 2

    if control_checkpoint is not None and control_output is not None:
        for required in (
            control_checkpoint,
            control_output,
            Path(str(control_output) + ".state.json"),
            Path(str(control_output) + ".progress.jsonl"),
        ):
            if not required.is_file():
                write_state(
                    state_path, "failed_missing_control_artifact",
                    missing_path=str(required),
                )
                return 2
        actual_control_sha256 = sha256(control_checkpoint)
        if actual_control_sha256 != args.annotation_pairs_control_sha256:
            write_state(
                state_path,
                "failed_control_checkpoint_integrity",
                control_checkpoint=str(control_checkpoint),
                expected_sha256=args.annotation_pairs_control_sha256,
                actual_sha256=actual_control_sha256,
            )
            return 2
        if not completed_sample(
            control_output,
            expected_candidates=args.spectra * args.candidates,
            checkpoint=control_checkpoint,
            inputs=inputs,
            references=references,
            seed=args.seed,
            candidates=args.candidates,
            final_attempts=args.final_attempts,
        ):
            write_state(
                state_path,
                "failed_control_protocol_mismatch",
                control_checkpoint=str(control_checkpoint),
                control_output=str(control_output),
                expected_condition_encoding_mode="cached_single_condition_expanded",
            )
            return 2

    cascade_checkpoint_sha256 = sha256(final_checkpoint)
    expected_candidates = args.spectra * args.candidates
    stages = [
        {
            "name": "global_only",
            "gpu": args.base_gpu,
            "config": str(base_config),
            "checkpoint": str(base_checkpoint),
            "output": str(run_dir / "seed42" / "global_only" / "test_samples.json"),
        },
        {
            "name": "cascade_supervised",
            "gpu": args.cascade_gpu,
            "config": str(cascade_stage / "run_config.yaml"),
            "checkpoint": str(final_checkpoint),
            "output": str(cascade_stage / "test_samples.json"),
        },
    ]
    if control_checkpoint is not None and control_output is not None:
        stages.append({
            "name": "annotation_pairs_control",
            "gpu": None,
            "checkpoint": str(control_checkpoint),
            "checkpoint_sha256": args.annotation_pairs_control_sha256,
            "output": str(control_output),
            "status": "reused_completed_cached_mode_evaluation",
        })
    processes: list[tuple[dict[str, Any], subprocess.Popen]] = []
    environment = os.environ.copy()
    environment.setdefault("OMP_NUM_THREADS", "1")
    write_state(
        state_path,
        "sampling",
        final_checkpoint=str(final_checkpoint),
        final_checkpoint_sha256=cascade_checkpoint_sha256,
        final_checkpoint_payload=final_payload,
        base_checkpoint_sha256=args.expected_base_sha256,
    )
    for stage in stages:
        output = Path(stage["output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        if completed_sample(
            output,
            expected_candidates=expected_candidates,
            checkpoint=Path(stage["checkpoint"]),
            inputs=inputs,
            references=references,
            seed=args.seed,
            candidates=args.candidates,
            final_attempts=args.final_attempts,
        ):
            stage["status"] = "already_complete"
            continue
        progress = Path(str(output) + ".progress.jsonl")
        if output.exists() and not progress.exists():
            write_state(
                state_path,
                "failed_existing_output_without_progress",
                stage=stage["name"],
                output=str(output),
            )
            return 2
        command = sample_command(
            config=Path(stage["config"]),
            checkpoint=Path(stage["checkpoint"]),
            inputs=inputs,
            references=references,
            output=output,
            seed=args.seed,
            candidates=args.candidates,
            final_attempts=args.final_attempts,
            metric_workers=args.metric_workers,
            resume=progress.is_file(),
        )
        stage["status"] = "launched"
        stage["command"] = command
        stage["output"] = str(output)
        child_environment = environment.copy()
        child_environment["CUDA_VISIBLE_DEVICES"] = str(stage["gpu"])
        try:
            process = subprocess.Popen(
                command,
                cwd=workspace,
                env=child_environment,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
        except Exception as error:
            write_state(
                state_path,
                "failed_sampling_launch",
                stage=stage["name"],
                error=repr(error),
            )
            return 2
        stage["pid"] = process.pid
        processes.append((stage, process))

    return_codes = []
    for stage, process in processes:
        code = process.wait()
        stage["return_code"] = code
        stage["status"] = "complete" if code == 0 else "failed"
        return_codes.append(code)
    for stage in stages:
        if not completed_sample(
            stage["output"],
            expected_candidates=expected_candidates,
            checkpoint=Path(stage["checkpoint"]),
            inputs=inputs,
            references=references,
            seed=args.seed,
            candidates=args.candidates,
            final_attempts=args.final_attempts,
        ):
            write_state(
                state_path,
                "failed_sampling_output",
                stages=stages,
                expected_candidates=expected_candidates,
            )
            return 2
    if any(return_codes):
        write_state(state_path, "failed_sampling", stages=stages)
        return 2

    write_state(state_path, "reporting", stages=stages)
    report_command = [
        sys.executable,
        "-m",
        "src.experiment_report_nist20",
        "--run-dir",
        str(run_dir),
        "--split",
        "test",
        "--seeds",
        str(args.seed),
        "--ablations",
        "global_only",
        "cascade_supervised",
    ]
    report_command.extend([
        "--stage-path",
        f"cascade_supervised={cascade_stage}",
    ])
    if control_output is not None:
        report_command.extend([
            "annotation_pairs_control",
            "--stage-path",
            f"annotation_pairs_control={control_output.parent}",
        ])
    report_environment = environment.copy()
    report_environment["CUDA_VISIBLE_DEVICES"] = ""
    report_process = subprocess.run(
        report_command,
        cwd=workspace,
        env=report_environment,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    if report_process.returncode != 0:
        write_state(
            state_path,
            "failed_report",
            stages=stages,
            report_command=report_command,
            report_return_code=report_process.returncode,
        )
        return 2

    summary_path = run_dir / "reports" / "test" / "summary.json"
    write_state(
        state_path,
        "complete",
        final_checkpoint=str(final_checkpoint),
        final_checkpoint_sha256=cascade_checkpoint_sha256,
        final_checkpoint_payload=final_payload,
        stages=stages,
        report_summary=str(summary_path),
        evaluator_outputs=[str(stage["output"]) for stage in stages],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
