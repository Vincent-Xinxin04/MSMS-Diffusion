#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="${PROJECT_ROOT:-/hpc2hdd/home/fye374/LDX/MSMS-Diffusion}"
DATA_DIR="$ROOT/data/Processed data/NIST20_third_subset/raw_data"
ANN_DIR="$ROOT/data/Processed data/NIST20_third_subset/annotation_data"
ENC_CKPT="$ROOT/checkpoints/encoders/pretrained_rebuild_batch512/best.pt"
OUT_DIR="$ROOT/checkpoints/decoders/base36_v2_no_physics_warmup_restored"
VAL64_OUT="$ROOT/experiment_records/remote_base36_v2_no_physics_warmup_restored"

cd "$ROOT"
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export PATH="/hpc2hdd/home/fye374/.conda/envs/dexinliu_MSDiffusion/bin:$PATH"

mkdir -p "$OUT_DIR" "$VAL64_OUT"

echo "START_BASE36_V2_NO_PHYSICS_WARMUP_RESTORED $(date -Is) commit=$(git rev-parse --short HEAD)"

python -m src.train_base_diffusion \
  --gpus 0 1 \
  --encoder-checkpoint "$ENC_CKPT" \
  --train-data "$DATA_DIR/train.json" \
  --val-data "$DATA_DIR/validation.json" \
  --train-references "$ANN_DIR/train_references.json.gz" \
  --val-references "$ANN_DIR/validation_references.json.gz" \
  --output-dir "$OUT_DIR" \
  --config "$ROOT/configs/stage1_base_v2.yaml" \
  --seed 42 \
  --loader-workers 4 \
  --set \
    model.physics_valence_loss_weight=0 \
    model.physics_hydrogen_loss_weight=0 \
    model.physics_aromatic_loss_weight=0

echo "BASE36_V2_NO_PHYSICS_WARMUP_RESTORED_TRAIN_DONE $(date -Is)"

CKPT="$OUT_DIR/joint36/latest.pt"
CFG="$OUT_DIR/joint36/run_config.yaml"

echo "=== RUNNING ZERO-REPAIR VAL64 EVALUATION ON $CKPT ==="
CUDA_VISIBLE_DEVICES=0 python -m src.sample \
  --config "$CFG" \
  --checkpoint "$CKPT" \
  --samples "$DATA_DIR/validation_inputs.jsonl.gz" \
  --reference-file "$ANN_DIR/validation_references.json.gz" \
  --output "$VAL64_OUT/base36_v2_no_physics_warmup_restored_val64_raw.json" \
  --max-samples 64 \
  --device cuda \
  --samples-per-input 100 \
  --final-step-attempts 32 \
  --require-connected \
  --bond-presence-logit-bias 0.0 \
  --common-random-numbers \
  --inference-mode \
  --skip-mces \
  --no-kekulize-guided-repair \
  --no-formula-guided-edge-repair \
  --metric-workers 4 \
  --seed 43 \
  --no-progress

echo "ALL_BASE36_V2_NO_PHYSICS_WARMUP_RESTORED_DONE $(date -Is)"
