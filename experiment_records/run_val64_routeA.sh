#!/usr/bin/env bash
set -euo pipefail

export PYTHONNOUSERSITE=1
export PATH="/hpc2hdd/home/fye374/.conda/envs/dexinliu_MSDiffusion/bin:$PATH"
cd /hpc2hdd/home/fye374/LDX/MSMS-Diffusion

ROOT="/hpc2hdd/home/fye374/LDX/MSMS-Diffusion"
S3_DIR="$ROOT/checkpoints/decoders/fragments/s3_proj_corr_12ep"
S3_CKPT="$S3_DIR/best.pt"
VAL_IN="$ROOT/data/Processed data/NIST20_third_subset/raw_data/validation_inputs.jsonl.gz"
VAL_REF="$ROOT/data/Processed data/NIST20_third_subset/annotation_data/validation_references.json.gz"
OUT_DIR="$ROOT/experiment_records/remote_routeA_val64"

mkdir -p "$OUT_DIR"
rm -f "$OUT_DIR"/val64_samples.json*

echo "=== ROUTE A PAIRED 64-SPECTRUM VALIDATION (Kekulize+Formula Repair + Freq Rank) $(date -Is) ==="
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
  --kekulize-guided-repair \
  --formula-guided-edge-repair \
  --rank-by-frequency \
  --common-random-numbers \
  --inference-mode \
  --bf16 \
  --skip-mces \
  --metric-workers 8 \
  --seed 43 \
  --no-progress

echo "ROUTE_A_VAL64_DONE $(date -Is)"
