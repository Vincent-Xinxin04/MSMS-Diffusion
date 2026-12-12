#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT=$(cd "$(dirname "$0")/.." && pwd)
RUN_ROOT="$PROJECT_ROOT/checkpoints/decoders/base36_fragment_relation_consistency_20261212"
TRAIN_DIR="$RUN_ROOT/training/seed42_consistency_weighted"
VALIDATION_DIR="$RUN_ROOT/validation_seed43_first64"
BASE_CHECKPOINT="$PROJECT_ROOT/checkpoints/decoders/base36_fragment_peak_async_20261210/seed42/joint_from_start/last_epoch.pt"
CONFIG="$PROJECT_ROOT/experiment_records/config_snapshots/base36_fragment_relation_consistency_20261212.yaml"
TRAIN_ANNOTATIONS="$PROJECT_ROOT/data/Processed data/NIST20_third_subset/annotation_data/train_annotation.jsonl.gz"
VALIDATION_ANNOTATIONS="$PROJECT_ROOT/data/Processed data/NIST20_third_subset/annotation_data/validation_annotation.jsonl.gz"
DATA_DIR="$PROJECT_ROOT/data/Processed data/NIST20_third_subset"
STATUS_FILE="$RUN_ROOT/launch_status.json"

if [[ -e "$RUN_ROOT" ]]; then
  echo "Refusing to reuse an existing experiment directory: $RUN_ROOT" >&2
  exit 90
fi
for required in "$BASE_CHECKPOINT" "$CONFIG" "$TRAIN_ANNOTATIONS" "$VALIDATION_ANNOTATIONS"; do
  [[ -f "$required" ]] || { echo "Missing required input: $required" >&2; exit 91; }
done

mkdir -p "$RUN_ROOT"
write_status() {
  local status=$1 stage=$2 pid=$3 exit_code=$4
  local tmp="$STATUS_FILE.tmp"
  printf '{"status":"%s","stage":"%s","pid":%s,"exit_code":%s,"updated_at":"%s"}\n' \
    "$status" "$stage" "$pid" "$exit_code" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$tmp"
  mv "$tmp" "$STATUS_FILE"
}

export PATH="/hpc2hdd/home/fye374/.conda/envs/dexinliu_MSDiffusion/bin:$PATH"
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

write_status running_training training "$$" -1
CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc_per_node=2 -m src.train \
  --config "$CONFIG" \
  --train-annotations "$TRAIN_ANNOTATIONS" \
  --val-annotations "$VALIDATION_ANNOTATIONS" \
  --initialize-from-checkpoint "$BASE_CHECKPOINT" \
  --ablation cascade_supervised \
  --seed 42 --epochs 14 --batch-size 32 \
  --max-train-batches 8 --max-val-batches 8 \
  --checkpoint-every-steps 4 --loader-workers 4 --prior-workers 8 \
  --run-dir "$TRAIN_DIR" \
  > "$RUN_ROOT/training_console.txt" 2>&1 &
TRAIN_PID=$!
write_status running_training training "$TRAIN_PID" -1
set +e
wait "$TRAIN_PID"
TRAIN_RC=$?
set -e
if [[ $TRAIN_RC -ne 0 ]]; then
  write_status failed training "$TRAIN_PID" "$TRAIN_RC"
  exit "$TRAIN_RC"
fi
if [[ ! -f "$TRAIN_DIR/last_epoch.pt" ]]; then
  write_status failed training "$TRAIN_PID" 92
  echo "Training exited successfully without last_epoch.pt" >&2
  exit 92
fi

write_status running_validation validation "$$" -1
set +e
CUDA_VISIBLE_DEVICES=0,1 python -u -m src.run_top10_nist20 \
  --stage "$TRAIN_DIR" \
  --checkpoint "$TRAIN_DIR/last_epoch.pt" \
  --data-dir "$DATA_DIR" \
  --output-dir "$VALIDATION_DIR" \
  --gpus 0 1 --split validation --seed 43 \
  --samples-per-input 100 --final-step-attempts 32 \
  --max-samples 64 --metric-workers 8 --skip-mces \
  > "$RUN_ROOT/validation_console.txt" 2>&1 &
VALIDATION_PID=$!
write_status running_validation validation "$VALIDATION_PID" -1
wait "$VALIDATION_PID"
VALIDATION_RC=$?
set -e
if [[ $VALIDATION_RC -ne 0 ]]; then
  write_status failed validation "$$" "$VALIDATION_RC"
  exit "$VALIDATION_RC"
fi
write_status completed complete "$$" 0
