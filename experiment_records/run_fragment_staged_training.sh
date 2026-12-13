#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="/hpc2hdd/home/fye374/LDX/MSMS-Diffusion"
RUN_ID="${1:-$(date +%Y%m%d_%H%M%S)}"
STAGE1_CHECKPOINT="${2:-}"
OUT="$ROOT/checkpoints/decoders/fragment_staged_training_${RUN_ID}"
CFG="$ROOT/experiment_records/config_snapshots/base36_fragment_peak_async_20261210.yaml"
BASE="$ROOT/checkpoints/archive/base36_17_49_66_immutable_20261130/joint36/checkpoint_epoch36.pt"
DATA="$ROOT/data/Processed data/NIST20_third_subset/annotation_data"
TRAIN="$DATA/train_annotation.jsonl.gz"
VAL="$DATA/validation_annotation.jsonl.gz"

cd "$ROOT"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate dexinliu_MSDiffusion
export PYTHONNOUSERSITE=1
mkdir -p "$OUT"

if [ -n "$(find "$OUT" -mindepth 1 -maxdepth 1 -print -quit)" ]; then
  echo "Refusing to overwrite non-empty run directory: $OUT" >&2
  exit 4
fi
if nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q '[0-9]'; then
  echo "Refusing to start: a GPU compute process is already using an available GPU." | tee -a "$OUT/launcher_console.txt"
  exit 3
fi
if [ -e "$OUT/pipeline_status.txt" ]; then
  echo "Refusing to overwrite existing pipeline status/artifacts: $OUT/pipeline_status.txt" | tee -a "$OUT/launcher_console.txt"
  exit 4
fi

git rev-parse HEAD > "$OUT/code_commit.txt"
sha256sum "$CFG" "$BASE" "$TRAIN" "$VAL" > "$OUT/input_sha256.txt"
nvidia-smi -q > "$OUT/gpu_before.txt"
date -Is > "$OUT/pipeline_started.txt"
echo "running" > "$OUT/pipeline_status.txt"

epoch_from_checkpoint() {
  PYTHONNOUSERSITE=1 python -c 'import sys, torch; print(int(torch.load(sys.argv[1], map_location="cpu", weights_only=False)["epoch"]))' "$1"
}

run_stage() {
  local stage="$1" run_dir="$2" epochs="$3" source_mode="$4" source_ckpt="${5:-}"
  mkdir -p "$run_dir"
  if [ -e "$run_dir/run_config.yaml" ] || [ -e "$run_dir/best.pt" ]; then
    echo "Refusing to overwrite existing stage: $run_dir" | tee -a "$OUT/launcher_console.txt"
    return 5
  fi
  {
    echo "stage=$stage"
    echo "started=$(date -Is)"
    echo "target_epochs=$epochs"
    echo "source_mode=$source_mode"
    echo "source_checkpoint=${source_ckpt:-$BASE}"
    if [ -n "$source_ckpt" ]; then sha256sum "$source_ckpt"; fi
  } > "$run_dir/stage_manifest.txt"

  local -a cmd=(python -m torch.distributed.run --standalone --nproc_per_node=2 -m src.train
    --config "$CFG"
    --train-annotations "$TRAIN"
    --val-annotations "$VAL"
    --seed 43
    --epochs "$epochs"
    --batch-size 16
    --loader-workers 2
    --prior-workers 8
    --checkpoint-every-steps 100
    --run-dir "$run_dir"
    --ablation cascade_supervised
    --training-stage "$stage")
  if [ "$source_mode" = "base" ]; then
    cmd+=(--initialize-from-base "$BASE" --use-base-encoder --allow-base-prior-mismatch)
  else
    cmd+=(--initialize-from-checkpoint "$source_ckpt")
  fi

  printf 'command=' >> "$run_dir/stage_manifest.txt"
  printf '%q ' "${cmd[@]}" >> "$run_dir/stage_manifest.txt"
  printf '\n' >> "$run_dir/stage_manifest.txt"
  CUDA_VISIBLE_DEVICES=0,1 "${cmd[@]}" > "$run_dir/console.txt" 2>&1 &
  local pid=$!
  echo "$pid" > "$run_dir/launcher.pid"
  echo "stage=$stage pid=$pid run_dir=$run_dir" | tee -a "$OUT/launcher_console.txt"
  local exit_code=0
  if wait "$pid"; then exit_code=0; else exit_code=$?; fi
  {
    echo "finished=$(date -Is)"
    echo "exit_code=$exit_code"
  } >> "$run_dir/stage_manifest.txt"
  if [ "$exit_code" -ne 0 ]; then
    printf '%s\t%s\t%s\n' "$stage" "$pid" "$exit_code" >> "$OUT/failed_stages.tsv"
    return "$exit_code"
  fi
  sha256sum "$run_dir/best.pt" "$run_dir/eval_metrics.json" >> "$run_dir/stage_manifest.txt"
  printf '%s\t%s\t%s\t%s\n' "$stage" "$pid" "$epochs" "$(date -Is)" >> "$OUT/completed_stages.tsv"
}

stage1="$OUT/01_fragment_pretrain"
stage2="$OUT/02_corrector_train"
stage3="$OUT/03_joint_finetune"
if [ -n "$STAGE1_CHECKPOINT" ]; then
  if [ ! -f "$STAGE1_CHECKPOINT" ]; then
    echo "Stage-1 checkpoint not found: $STAGE1_CHECKPOINT" >&2
    echo "stopped_before_corrector_train_missing_stage1_checkpoint" > "$OUT/pipeline_status.txt"
    exit 5
  fi
  source_stage1="$STAGE1_CHECKPOINT"
  printf 'stage1_checkpoint=%s\n' "$source_stage1" > "$OUT/inherited_stage1_checkpoint.txt"
  sha256sum "$source_stage1" >> "$OUT/inherited_stage1_checkpoint.txt"
else
  # initialize-from-base loads weights but resets the epoch counter; stage 1
  # therefore targets 12, not Base36's checkpoint epoch plus 12.
  if ! run_stage fragment_pretrain "$stage1" 12 base; then
    echo "stopped_after_fragment_pretrain_failure" > "$OUT/pipeline_status.txt"
    exit 1
  fi
  source_stage1="$stage1/best.pt"
fi

e1=$(epoch_from_checkpoint "$source_stage1")
if ! run_stage corrector_train "$stage2" "$((e1 + 12))" checkpoint "$source_stage1"; then
  echo "stopped_after_corrector_train_failure" > "$OUT/pipeline_status.txt"
  exit 1
fi
e2=$(epoch_from_checkpoint "$stage2/best.pt")
if ! run_stage joint_finetune "$stage3" "$((e2 + 4))" checkpoint "$stage2/best.pt"; then
  echo "stopped_after_joint_finetune_failure" > "$OUT/pipeline_status.txt"
  exit 1
fi

date -Is > "$OUT/pipeline_finished.txt"
echo "completed" > "$OUT/pipeline_status.txt"
