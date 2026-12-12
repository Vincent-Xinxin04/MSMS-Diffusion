#!/usr/bin/env bash
set -u

ROOT="/hpc2hdd/home/fye374/LDX/MSMS-Diffusion"
OUT="$ROOT/checkpoints/decoders/fragment_tier_prior_pilot_20261212"
CFG="$ROOT/experiment_records/config_snapshots/base36_fragment_peak_async_20261210.yaml"
INIT="$ROOT/checkpoints/decoders/base36_fragment_peak_async_20261210/seed42/joint_from_start/last_epoch.pt"
TRAIN="$ROOT/data/Processed data/NIST20_third_subset/annotation_data/train_annotation.jsonl.gz"
VAL="$ROOT/data/Processed data/NIST20_third_subset/annotation_data/validation_annotation.jsonl.gz"
VINPUT="$ROOT/checkpoints/decoders/fragment_sinkhorn_mapping_screen_20261212/validation_first64.jsonl"
VREF="$ROOT/data/Processed data/NIST20_third_subset/annotation_data/validation_references.json.gz"
mkdir -p "$OUT"
cd "$ROOT"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate dexinliu_MSDiffusion
export PYTHONNOUSERSITE=1

date -Is > "$OUT/launcher_started.txt"
git rev-parse HEAD > "$OUT/code_commit.txt"
sha256sum "$CFG" "$INIT" "$TRAIN" "$VAL" "$VINPUT" "$VREF" > "$OUT/input_sha256.txt"
nvidia-smi -q > "$OUT/gpu_before.txt"

train_arm() {
  local label="$1" gpu="$2" decay="$3"
  local run="$OUT/$label/train_epoch13"
  mkdir -p "$run"
  CUDA_VISIBLE_DEVICES="$gpu" nohup python -u -m src.train \
    --config "$CFG" --train-annotations "$TRAIN" --val-annotations "$VAL" \
    --seed 43 --epochs 13 --batch-size 32 \
    --max-train-batches 32 --max-val-batches 2 --loader-workers 2 \
    --checkpoint-every-steps 8 --run-dir "$run" \
    --initialize-from-checkpoint "$INIT" --ablation cascade_supervised \
    --set "model.fragment_evidence_tier_prior_decay=$decay" \
    > "$run/console.txt" 2>&1 < /dev/null &
  echo $! > "$OUT/$label/train.pid"
}

train_arm control 0 0.0
train_arm tier_prior 1 0.5
echo "control_pid=$(cat "$OUT/control/train.pid") tier_prior_pid=$(cat "$OUT/tier_prior/train.pid")" > "$OUT/train_pair_status.txt"
wait "$(cat "$OUT/control/train.pid")"; C=$?
wait "$(cat "$OUT/tier_prior/train.pid")"; T=$?
echo "control_exit=$C tier_prior_exit=$T" >> "$OUT/train_pair_status.txt"
date -Is > "$OUT/training_finished.txt"
if [ "$C" -ne 0 ] || [ "$T" -ne 0 ]; then
  echo "training_failed" > "$OUT/final_status.txt"
  exit 1
fi

sample_arm() {
  local label="$1" gpu="$2"
  local ckpt="$OUT/$label/train_epoch13/best.pt"
  CUDA_VISIBLE_DEVICES="$gpu" nohup python -u -m src.sample \
    --config "$CFG" --checkpoint "$ckpt" --samples "$VINPUT" \
    --reference-file "$VREF" --output "$OUT/$label/validation_samples.json" \
    --device cuda --ablation cascade_supervised --seed 43 \
    --samples-per-input 100 --final-step-attempts 32 \
    --trace-steps 500 250 100 20 1 --common-random-numbers \
    --skip-mces --metric-workers 1 --no-progress \
    > "$OUT/$label/sample_console.txt" 2>&1 < /dev/null &
  echo $! > "$OUT/$label/sample.pid"
}
sample_arm control 0
sample_arm tier_prior 1
echo "control_pid=$(cat "$OUT/control/sample.pid") tier_prior_pid=$(cat "$OUT/tier_prior/sample.pid")" > "$OUT/sample_pair_status.txt"
wait "$(cat "$OUT/control/sample.pid")"; C=$?
wait "$(cat "$OUT/tier_prior/sample.pid")"; T=$?
echo "control_exit=$C tier_prior_exit=$T" >> "$OUT/sample_pair_status.txt"
date -Is > "$OUT/evaluation_finished.txt"
if [ "$C" -eq 0 ] && [ "$T" -eq 0 ]; then
  echo "completed" > "$OUT/final_status.txt"
else
  echo "evaluation_failed" > "$OUT/final_status.txt"
  exit 1
fi
