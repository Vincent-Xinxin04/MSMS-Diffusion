#!/usr/bin/env bash
set -u

if [[ $# -ne 5 ]]; then
  echo "usage: $0 PROJECT_ROOT RUN_DIR BASE36_CHECKPOINT TRAIN_ANNOTATIONS SOURCE_CONFIG" >&2
  exit 2
fi

PROJECT_ROOT=$1
RUN_DIR=$2
BASE36_CHECKPOINT=$3
TRAIN_ANNOTATIONS=$4
SOURCE_CONFIG=$5
PROJECT_ROOT=$(cd "$PROJECT_ROOT" && pwd) || exit 3
[[ "$RUN_DIR" = /* ]] || RUN_DIR="$PROJECT_ROOT/$RUN_DIR"
[[ "$BASE36_CHECKPOINT" = /* ]] || BASE36_CHECKPOINT="$PROJECT_ROOT/$BASE36_CHECKPOINT"
[[ "$TRAIN_ANNOTATIONS" = /* ]] || TRAIN_ANNOTATIONS="$PROJECT_ROOT/$TRAIN_ANNOTATIONS"
[[ "$SOURCE_CONFIG" = /* ]] || SOURCE_CONFIG="$PROJECT_ROOT/$SOURCE_CONFIG"
PYTHON=/hpc2hdd/home/fye374/.conda/envs/dexinliu_MSDiffusion/bin/python
CONDA_BIN=/hpc2hdd/home/fye374/.conda/envs/dexinliu_MSDiffusion/bin
STATUS_FILE="$RUN_DIR/launch_status.json"

cd "$PROJECT_ROOT" || exit 3
mkdir -p "$RUN_DIR"
write_status() {
  local state=$1 stage=$2 exit_code=$3 checkpoint=${4:-}
  local checkpoint_hash=""
  if [[ -n "$checkpoint" && -f "$checkpoint" ]]; then
    checkpoint_hash=$(sha256sum "$checkpoint" | awk '{print $1}')
  fi
  local tmp="$STATUS_FILE.tmp"
  printf '{"status":"%s","stage":"%s","exit_code":%s,"checkpoint":"%s","checkpoint_sha256":"%s","updated_at_utc":"%s"}\n' \
    "$state" "$stage" "$exit_code" "$checkpoint" "$checkpoint_hash" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$tmp"
  mv "$tmp" "$STATUS_FILE"
}

verify_checkpoint() {
  "$PYTHON" - "$1" "$2" "$3" <<'PY'
import sys
import torch
payload = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
expected_epoch = int(sys.argv[2])
expected_step = int(sys.argv[3])
if int(payload.get("epoch", -1)) != expected_epoch:
    raise SystemExit(f"checkpoint epoch mismatch: {payload.get('epoch')} != {expected_epoch}")
if int(payload.get("global_step", -1)) != expected_step:
    raise SystemExit(f"checkpoint global_step mismatch: {payload.get('global_step')} != {expected_step}")
if payload.get("ablation_mode") != "cascade_supervised":
    raise SystemExit(f"unexpected ablation: {payload.get('ablation_mode')}")
if 'fragment_peak_time_gate.0.weight' not in payload.get('model', {}):
    raise SystemExit('checkpoint lacks the timestep-conditioned peak evidence gate')
PY
}

export PATH="$CONDA_BIN:$PATH"
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

PHASE1_DIR="$RUN_DIR/fragment_warmup"
PHASE1_CKPT="$PHASE1_DIR/last_epoch.pt"
PHASE2_DIR="$RUN_DIR/joint_correction"
PHASE2_CKPT="$PHASE2_DIR/last_epoch.pt"

write_status running fragment_warmup -1
CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc_per_node=2 -m src.train \
  --config "$SOURCE_CONFIG" \
  --train-annotations "$TRAIN_ANNOTATIONS" \
  --skip-validation --seed 42 --epochs 4 --batch-size 32 \
  --loader-workers 4 --prior-workers 8 --ablation cascade_supervised \
  --initialize-from-base "$BASE36_CHECKPOINT" --use-base-encoder \
  --allow-base-prior-mismatch --run-dir "$PHASE1_DIR" \
  --set model.freeze_spectrum_encoder=true model.freeze_fragment_relation_encoder=false \
        model.freeze_edge_corrector=true model.projected_edge_presence_loss_scope=projected_pairs \
        model.correction_trust_gate_enabled=false model.correction_time_gate_enabled=false \
        model.fragment_peak_time_gate_enabled=true \
        model.freeze_fragment_peak_time_gate=true \
        train.lr=0.00002 train.warmup_steps=1000 \
  >/dev/null 2>&1
phase1_rc=$?
if [[ $phase1_rc -ne 0 ]]; then
  write_status failed fragment_warmup "$phase1_rc" "$PHASE1_CKPT"
  exit "$phase1_rc"
fi
if ! verify_checkpoint "$PHASE1_CKPT" 4 1808; then
  write_status failed fragment_warmup 90 "$PHASE1_CKPT"
  exit 90
fi
write_status completed fragment_warmup 0 "$PHASE1_CKPT"

write_status running joint_correction -1
CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc_per_node=2 -m src.train \
  --config "$SOURCE_CONFIG" \
  --train-annotations "$TRAIN_ANNOTATIONS" \
  --skip-validation --seed 42 --epochs 12 --batch-size 32 \
  --loader-workers 4 --prior-workers 8 --ablation cascade_supervised \
  --resume "$PHASE1_CKPT" --resume-reset-optimizer --run-dir "$PHASE2_DIR" \
  --set model.freeze_spectrum_encoder=true model.freeze_fragment_relation_encoder=false \
        model.freeze_edge_corrector=false model.projected_edge_presence_loss_scope=projected_pairs \
        model.correction_trust_gate_enabled=false model.correction_time_gate_enabled=false \
        model.fragment_peak_time_gate_enabled=true \
        model.freeze_fragment_peak_time_gate=false \
        train.lr=0.00002 \
  >/dev/null 2>&1
phase2_rc=$?
if [[ $phase2_rc -ne 0 ]]; then
  write_status failed joint_correction "$phase2_rc" "$PHASE2_CKPT"
  exit "$phase2_rc"
fi
if ! verify_checkpoint "$PHASE2_CKPT" 12 5424; then
  write_status failed joint_correction 91 "$PHASE2_CKPT"
  exit 91
fi
write_status completed joint_correction 0 "$PHASE2_CKPT"

