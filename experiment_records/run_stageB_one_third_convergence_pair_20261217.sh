#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="${PROJECT_ROOT:-/hpc2hdd/home/fye374/LDX/MSMS-Diffusion}"
CONFIG="$ROOT/checkpoints/decoders/fragments/stage2proj/03stage3/control/run_config.yaml"
CHECKPOINT="$ROOT/checkpoints/decoders/fragments/stage2proj/03stage3/control/last_epoch.pt"
TRAIN_ANNOTATIONS="$ROOT/data/Processed data/NIST20_third_subset/annotation_data/train_annotation.jsonl.gz"
VAL_ANNOTATIONS="$ROOT/data/Processed data/NIST20_third_subset/annotation_data/validation_annotation.jsonl.gz"
OUTPUT_ROOT="$ROOT/checkpoints/decoders/fragments/stage2proj/03stage3"
AUDIT_ROOT="$ROOT/experiment_records/remote_stageB_one_third_convergence_20261217"
GPU_ID="${STAGEB_GPU_ID:-0}"
MIN_FREE_MIB="${STAGEB_MIN_FREE_MIB:-30000}"
SEED=42
BATCH_SIZE=16
MAX_TRAIN_BATCHES=601
MAX_VAL_BATCHES=8
START_EPOCH=14
NUM_EPOCHS=17
EXPECTED_CHECKPOINT_SHA256=ff58af2a40c5529d2907f7155fc6b5785efcc74e8bdc5f23f526aa0a21ed8af3
CONTROL_RUN="$OUTPUT_ROOT/stageB_convergence_control_b16_601x3_seed42_20261217"
TREATMENT_RUN="$OUTPUT_ROOT/stageB_convergence_matching_b16_601x3_seed42_20261217"

cd "$ROOT"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate dexinliu_MSDiffusion
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

for path in "$CONFIG" "$CHECKPOINT" "$TRAIN_ANNOTATIONS" "$VAL_ANNOTATIONS"; do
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

mkdir -p "$AUDIT_ROOT"
echo "code_commit=$(git rev-parse HEAD)"
echo "checkpoint_sha256=$EXPECTED_CHECKPOINT_SHA256"
echo "gpu_id=$GPU_ID gpu_free_mib=$free_mib"
echo "seed=$SEED batch_size=$BATCH_SIZE batches_per_epoch=$MAX_TRAIN_BATCHES epochs=$((NUM_EPOCHS - START_EPOCH)) val_batches=$MAX_VAL_BATCHES"
echo "train_annotation_records=28842 train_presentations_per_epoch=$((BATCH_SIZE * MAX_TRAIN_BATCHES)) train_fraction_per_epoch=$(python -c "print(f'{$BATCH_SIZE*$MAX_TRAIN_BATCHES/28842:.4f}')")"

run_arm() {
  local arm_name="$1"
  local run_dir="$2"
  local slot_matching_enabled="$3"
  local arm_free_mib
  arm_free_mib="$(nvidia-smi --id="$GPU_ID" --query-gpu=memory.free --format=csv,noheader,nounits | tr -d '[:space:]')"
  if [[ "$arm_free_mib" -lt "$MIN_FREE_MIB" ]]; then
    echo "GPU $GPU_ID has only ${arm_free_mib} MiB free before arm=$arm_name" >&2
    exit 5
  fi
  echo "START arm=$arm_name candidate_slot_matching=$slot_matching_enabled run_dir=$run_dir gpu_free_mib=$arm_free_mib"
  python -m src.train \
    --config "$CONFIG" \
    --initialize-from-checkpoint "$CHECKPOINT" \
    --train-annotations "$TRAIN_ANNOTATIONS" \
    --val-annotations "$VAL_ANNOTATIONS" \
    --ablation cascade_supervised \
    --training-stage fragment_pretrain \
    --run-dir "$run_dir" \
    --seed "$SEED" \
    --epochs "$NUM_EPOCHS" \
    --batch-size "$BATCH_SIZE" \
    --loader-workers 0 \
    --max-train-batches "$MAX_TRAIN_BATCHES" \
    --max-val-batches "$MAX_VAL_BATCHES" \
    --diagnostic-batches 0 \
    --set \
      model.fragment_candidate_slot_matching_enabled="$slot_matching_enabled" \
      model.fragment_local_active_loss_weight=0.5 \
      model.fragment_membership_loss_weight=1.0 \
      model.fragment_candidate_conditioned_relation_loss_enabled=false \
      model.fragment_mapping_unmatched_supervision_enabled=false \
      model.fragment_mapping_matched_assignment_supervision_enabled=false \
      model.fragment_mapping_unmatched_bias=0.0
  echo "DONE arm=$arm_name completed=$(date -Is)"
}

run_arm control "$CONTROL_RUN" false
run_arm matching "$TREATMENT_RUN" true

for arm in control matching; do
  if [[ "$arm" == "control" ]]; then checkpoint_path="$CONTROL_RUN/last_epoch.pt"; else checkpoint_path="$TREATMENT_RUN/last_epoch.pt"; fi
  python -m src.audit_fragment_slot_graph \
    --config "$CONFIG" --checkpoint "$checkpoint_path" \
    --annotations "$VAL_ANNOTATIONS" \
    --output "$AUDIT_ROOT/${arm}_validation_random512_seed43_t100.json" \
    --split-label validation --random-samples 512 --sample-seed 43 \
    --seed 43 --timestep 100
  python -m src.audit_fragment_joint_mapping \
    --config "$CONFIG" --checkpoint "$checkpoint_path" \
    --annotations "$VAL_ANNOTATIONS" \
    --output "$AUDIT_ROOT/${arm}_mapping_validation_first128_seed42_t100.json" \
    --max-samples 128 --seed 42 --timestep 100
done

echo "gpu_after=$(nvidia-smi --id="$GPU_ID" --query-gpu=memory.free,memory.used,utilization.gpu --format=csv,noheader)"
