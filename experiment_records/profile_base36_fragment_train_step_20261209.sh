#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 5 || $# -gt 6 ]]; then
  echo "usage: $0 PROJECT_ROOT PROFILE_DIR CHECKPOINT TRAIN_ANNOTATIONS SOURCE_CONFIG [PROFILE_STEPS]" >&2
  exit 2
fi

PROJECT_ROOT=$(cd "$1" && pwd)
PROFILE_DIR=$2
[[ "$PROFILE_DIR" = /* ]] || PROFILE_DIR="$PROJECT_ROOT/$PROFILE_DIR"
CHECKPOINT=$3
[[ "$CHECKPOINT" = /* ]] || CHECKPOINT="$PROJECT_ROOT/$CHECKPOINT"
TRAIN_ANNOTATIONS=$4
[[ "$TRAIN_ANNOTATIONS" = /* ]] || TRAIN_ANNOTATIONS="$PROJECT_ROOT/$TRAIN_ANNOTATIONS"
SOURCE_CONFIG=$5
[[ "$SOURCE_CONFIG" = /* ]] || SOURCE_CONFIG="$PROJECT_ROOT/$SOURCE_CONFIG"
PROFILE_STEPS=${6:-1}
if ! [[ "$PROFILE_STEPS" =~ ^[1-9][0-9]*$ ]]; then
  echo "PROFILE_STEPS must be a positive integer" >&2
  exit 2
fi

PYTHON=/hpc2hdd/home/fye374/.conda/envs/dexinliu_MSDiffusion/bin/python
CONDA_BIN=/hpc2hdd/home/fye374/.conda/envs/dexinliu_MSDiffusion/bin
STATUS_FILE="$PROFILE_DIR/profile_status.json"
mkdir -p "$PROFILE_DIR"
cd "$PROJECT_ROOT"

write_status() {
  "$PYTHON" - "$STATUS_FILE" "$1" "${2:-}" "${3:-}" <<'PY'
import datetime, json, os, pathlib, sys
path = pathlib.Path(sys.argv[1])
payload = {
    "status": sys.argv[2],
    "exit_code": int(sys.argv[3]) if sys.argv[3] else None,
    "message": sys.argv[4] or None,
    "updated_at_utc": datetime.datetime.now(datetime.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
}
tmp = path.with_suffix(path.suffix + ".tmp")
tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
os.replace(tmp, path)
PY
}

export PATH="$CONDA_BIN:$PATH"
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
PROFILE_EPOCHS=$("$PYTHON" - "$CHECKPOINT" <<'PY'
import sys
import torch

checkpoint = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
print(int(checkpoint.get("epoch", 0)) + 1)
PY
)
write_status running "" "Profiling $PROFILE_STEPS training batches into an isolated output directory."

set +e
profile_stderr=$(CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc_per_node=2 -m src.train \
  --config "$SOURCE_CONFIG" \
  --train-annotations "$TRAIN_ANNOTATIONS" \
  --skip-validation --seed 42 --epochs "$PROFILE_EPOCHS" --batch-size 32 \
  --loader-workers 4 --prior-workers 8 --ablation cascade_supervised \
  --resume "$CHECKPOINT" --resume-restart-epoch --resume-reset-optimizer \
  --max-train-batches "$PROFILE_STEPS" --profile-steps "$PROFILE_STEPS" --run-dir "$PROFILE_DIR" \
  --set model.freeze_spectrum_encoder=true model.freeze_fragment_relation_encoder=false \
        model.freeze_edge_corrector=true model.projected_edge_presence_loss_scope=projected_pairs \
        model.correction_trust_gate_enabled=false model.correction_time_gate_enabled=false \
        train.lr=0.00002 \
  2>&1 >/dev/null)
rc=$?
set -e

if [[ $rc -eq 0 ]] && [[ -s "$PROFILE_DIR/train_profile_rank0.json" ]] && [[ -s "$PROFILE_DIR/train_profile_rank1.json" ]]; then
  write_status completed 0 "Both compact rank timing summaries were exported; source training checkpoint was not modified."
else
  failure_rc=$rc
  [[ $failure_rc -ne 0 ]] || failure_rc=1
  error_summary=$(printf '%s\n' "$profile_stderr" | tail -n 12 | tr '\n' ' ' | cut -c1-1200)
  [[ -n "$error_summary" ]] || error_summary="Profiler exited successfully but one or both rank timing summaries are missing."
  write_status failed "$failure_rc" "$error_summary"
  exit "$failure_rc"
fi
