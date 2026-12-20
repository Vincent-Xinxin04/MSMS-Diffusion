#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="${PROJECT_ROOT:-/hpc2hdd/home/fye374/LDX/MSMS-Diffusion}"
DATA_DIR="$ROOT/data/Processed data/NIST20_third_subset/raw_data"
ANN_DIR="$ROOT/data/Processed data/NIST20_third_subset/annotation_data"
OUT_DIR="$ROOT/checkpoints/decoders/base36_v2"
VAL64_OUT="$ROOT/experiment_records/remote_base36_v2_val64"

cd "$ROOT"
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PATH="/hpc2hdd/home/fye374/.conda/envs/dexinliu_MSDiffusion/bin:$PATH"

mkdir -p "$OUT_DIR" "$VAL64_OUT"

NPROC="${NPROC:-2}"
echo "START_BASE36_V2_PHYS $(date -Is) nproc=$NPROC commit=$(git rev-parse --short HEAD)"

if [[ "$NPROC" -gt 1 ]]; then
  TRAIN_CMD=(torchrun --standalone --nproc_per_node="$NPROC" -m src.train)
  PER_GPU_BS=16
else
  TRAIN_CMD=(python -m src.train)
  PER_GPU_BS=32
fi

"${TRAIN_CMD[@]}" \
  --config checkpoints/decoders/base36/run_config.yaml \
  --outdir "$OUT_DIR" \
  --train-references "$ANN_DIR/train_references.json.gz" \
  --val-references "$ANN_DIR/validation_references.json.gz" \
  --seed 42 \
  --epochs 36 \
  --batch-size "$PER_GPU_BS" \
  --set \
    "dataset.train_data=$DATA_DIR/train.json" \
    "dataset.val_data=$DATA_DIR/validation.json" \
    dataset.train_annotations=null \
    dataset.val_annotations=null \
    dataset.test_annotations=null \
    model.ablation=global_only \
    model.freeze_spectrum_encoder=false \
    model.freeze_base_diffusion=false \
    model.base_valence_projection=true \
    model.physics_valence_loss_weight=0.2 \
    model.physics_hydrogen_loss_weight=0.2 \
    model.physics_aromatic_loss_weight=0.2 \
    model.physics_loss_max_t_norm=0.4 \
    train.training_stage=legacy \
    train.lr=4e-5 \
    train.encoder_lr=4e-6 \
    train.warmup_steps=500 \
    train.num_workers=4 \
    train.save_interval=6 \
    train.amp=true \
    train.amp_dtype=bfloat16

echo "BASE36_V2_TRAIN_DONE $(date -Is)"

CKPT="$OUT_DIR/best.pt"
if [[ ! -f "$CKPT" ]]; then
  CKPT="$OUT_DIR/checkpoint_epoch36.pt"
fi

echo "=== RUNNING ZERO-REPAIR VAL64 EVALUATION ON $CKPT ==="
CUDA_VISIBLE_DEVICES=0 python -m src.sample \
  --config "$OUT_DIR/run_config.yaml" \
  --checkpoint "$CKPT" \
  --samples "$DATA_DIR/validation_inputs.jsonl.gz" \
  --reference-file "$ANN_DIR/validation_references.json.gz" \
  --output "$VAL64_OUT/base36_v2_val64_raw.json" \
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

echo "ALL_BASE36_V2_DONE $(date -Is)"
