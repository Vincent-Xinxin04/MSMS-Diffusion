#!/usr/bin/env bash
set -euo pipefail

export PYTHONNOUSERSITE=1
export PATH="/hpc2hdd/home/fye374/.conda/envs/dexinliu_MSDiffusion/bin:$PATH"
ROOT="/hpc2hdd/home/fye374/LDX/MSMS-Diffusion"
cd "$ROOT"

S3_DIR="$ROOT/checkpoints/decoders/fragments/s3_proj_corr_12ep"
S3_CKPT="$S3_DIR/best.pt"
VAL_IN="$ROOT/data/Processed data/NIST20_third_subset/raw_data/validation_inputs.jsonl.gz"
VAL_REF="$ROOT/data/Processed data/NIST20_third_subset/annotation_data/validation_references.json.gz"
OUT_DIR="$ROOT/experiment_records/remote_midtemp_val64"

mkdir -p "$OUT_DIR"
rm -f "$OUT_DIR"/val64_samples.json*

echo "=== MID-TEMP 1.12 PAIRED 64-SPECTRUM VALIDATION (s3_proj_corr_12ep/best.pt) $(date -Is) ==="
CUDA_VISIBLE_DEVICES=0 python -m src.sample \
  --config "$S3_DIR/run_config.yaml" \
  --checkpoint "$S3_CKPT" \
  --samples "$VAL_IN" \
  --reference-file "$VAL_REF" \
  --output "$OUT_DIR/val64_samples.json" \
  --device cuda \
  --samples-per-input 100 \
  --max-samples 64 \
  --final-step-attempts 32 \
  --require-connected \
  --bond-presence-logit-bias 0.0 \
  --mid-temp 1.12 \
  --mid-temp-min-t 0.3 \
  --mid-temp-max-t 0.8 \
  --rank-by-frequency \
  --common-random-numbers \
  --inference-mode \
  --bf16 \
  --skip-mces \
  --metric-workers 8 \
  --seed 43 \
  --no-progress

echo "MIDTEMP_VAL64_DONE $(date -Is)"
