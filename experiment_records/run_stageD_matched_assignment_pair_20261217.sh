#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="${PROJECT_ROOT:-/hpc2hdd/home/fye374/LDX/MSMS-Diffusion}"
CONFIG="$ROOT/checkpoints/decoders/fragments/stage2proj/03stage3/control/run_config.yaml"
CHECKPOINT="$ROOT/checkpoints/decoders/fragments/stage2proj/03stage3/control/last_epoch.pt"
TRAIN_ANNOTATIONS="$ROOT/data/Processed data/NIST20_third_subset/annotation_data/train_annotation.jsonl.gz"
OUTPUT_ROOT="$ROOT/checkpoints/decoders/fragments/stage2proj/03stage3"
GPU_ID="${STAGED_GPU_ID:-0}"
MIN_FREE_MIB="${STAGED_MIN_FREE_MIB:-30000}"
SEED=42
BATCH_SIZE=16
MAX_TRAIN_BATCHES=128
NUM_EPOCHS=15
EXPECTED_CHECKPOINT_SHA256=ff58af2a40c5529d2907f7155fc6b5785efcc74e8bdc5f23f526aa0a21ed8af3
CONTROL_RUN="$OUTPUT_ROOT/stageD_matched_assignment_control_b16_steps128_e15_20261217"
TREATMENT_RUN="$OUTPUT_ROOT/stageD_matched_assignment_treatment_b16_steps128_e15_20261217"

cd "$ROOT"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate dexinliu_MSDiffusion
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

for path in "$CONFIG" "$CHECKPOINT" "$TRAIN_ANNOTATIONS"; do
  [[ -s "$path" ]] || { echo "Missing required file: $path" >&2; exit 2; }
done
for run_dir in "$CONTROL_RUN" "$TREATMENT_RUN"; do
  [[ ! -e "$run_dir" ]] || { echo "Refusing to overwrite $run_dir" >&2; exit 3; }
done
[[ "$(sha256sum "$CHECKPOINT" | awk '{print $1}')" == "$EXPECTED_CHECKPOINT_SHA256" ]] || {
  echo "Stage-3 checkpoint hash mismatch" >&2; exit 4;
}
free_mib="$(nvidia-smi --id="$GPU_ID" --query-gpu=memory.free --format=csv,noheader,nounits | tr -d '[:space:]')"
if [[ "$free_mib" -lt "$MIN_FREE_MIB" ]]; then
  echo "GPU $GPU_ID has only ${free_mib} MiB free, below ${MIN_FREE_MIB} MiB" >&2
  exit 5
fi

echo "code_commit=$(git rev-parse HEAD)"
echo "checkpoint_sha256=$EXPECTED_CHECKPOINT_SHA256"
echo "gpu_id=$GPU_ID gpu_free_mib=$free_mib"
echo "seed=$SEED batch_size=$BATCH_SIZE max_train_batches=$MAX_TRAIN_BATCHES epochs=$NUM_EPOCHS"

run_arm() {
  local arm_name="$1"
  local run_dir="$2"
  local matched_assignment_enabled="$3"
  local arm_free_mib
  arm_free_mib="$(nvidia-smi --id="$GPU_ID" --query-gpu=memory.free --format=csv,noheader,nounits | tr -d '[:space:]')"
  if [[ "$arm_free_mib" -lt "$MIN_FREE_MIB" ]]; then
    echo "GPU $GPU_ID has only ${arm_free_mib} MiB free before arm=$arm_name" >&2
    exit 5
  fi
  echo "START arm=$arm_name matched_assignment_supervision=$matched_assignment_enabled run_dir=$run_dir"
  echo "arm_gpu_free_mib=$arm_free_mib"
  python -m src.train \
    --config "$CONFIG" \
    --initialize-from-checkpoint "$CHECKPOINT" \
    --train-annotations "$TRAIN_ANNOTATIONS" \
    --ablation cascade_supervised \
    --training-stage fragment_pretrain \
    --run-dir "$run_dir" \
    --seed "$SEED" \
    --epochs "$NUM_EPOCHS" \
    --batch-size "$BATCH_SIZE" \
    --loader-workers 0 \
    --max-train-batches "$MAX_TRAIN_BATCHES" \
    --diagnostic-batches 0 \
    --skip-validation \
    --set \
      model.fragment_candidate_slot_matching_enabled=true \
      model.fragment_local_active_loss_weight=0.5 \
      model.fragment_candidate_conditioned_relation_loss_enabled=true \
      model.fragment_candidate_relation_peak_pair_limit=16 \
      model.fragment_mapping_unmatched_supervision_enabled=false \
      model.fragment_mapping_matched_assignment_supervision_enabled="$matched_assignment_enabled" \
      model.fragment_mapping_unmatched_bias=0.0
  echo "DONE arm=$arm_name completed=$(date -Is)"
}

run_arm control "$CONTROL_RUN" false
run_arm treatment "$TREATMENT_RUN" true
echo "gpu_after=$(nvidia-smi --id="$GPU_ID" --query-gpu=memory.free,memory.used,utilization.gpu --format=csv,noheader)"
