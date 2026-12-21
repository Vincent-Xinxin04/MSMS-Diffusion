#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="${PROJECT_ROOT:-/hpc2hdd/home/fye374/LDX/MSMS-Diffusion}"
DATA_DIR="$ROOT/data/Processed data/NIST20_third_subset/raw_data"
ANN_DIR="$ROOT/data/Processed data/NIST20_third_subset/annotation_data"
S2_CKPT="$ROOT/checkpoints/decoders/fragments/v3_s2_12ep/best.pt"
ADAPT_DIR="$ROOT/checkpoints/decoders/fragments/v4_adapt_10ep"
CORR_DIR="$ROOT/checkpoints/decoders/fragments/v4_corr_8ep"
OUT_EVAL="$ROOT/experiment_records/remote_v4_module23"

cd "$ROOT"
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PATH="/hpc2hdd/home/fye374/.conda/envs/dexinliu_MSDiffusion/bin:$PATH"

mkdir -p "$ADAPT_DIR" "$CORR_DIR" "$OUT_EVAL"

echo "START_V4_MODULE23_2GPU $(date -Is) commit=$(git rev-parse --short HEAD)"

# ============================================================
# 1. Module 2: Upgraded Stage 3A (backbone_adapt, 10 epochs, 2x A800 DDP)
#    - GlobalTopologyHead (8-dim) + Peak Physical Summary (6-dim)
#    - LoRA rank=16 at full base_lr=2e-4 (fixed 2e-6 throttle bug!)
#    - Top-2 GraphTransformer layers unfrozen at base_diffusion_lr=2e-5
# ============================================================
ADAPT_START_EP="$(python -c "import torch; print(int(torch.load('$S2_CKPT', map_location='cpu', weights_only=False).get('epoch', 0)))")"
ADAPT_TARGET_EP=$((ADAPT_START_EP + 10))
echo "=== STAGE 3A (Module 2, ${ADAPT_START_EP} -> ${ADAPT_TARGET_EP}, 2x A800 DDP) $(date -Is) ==="
torchrun --standalone --nnodes=1 --nproc_per_node=2 -m src.train \
  --config "$ROOT/configs/stage3a_fragment_backbone_adapt.yaml" \
  --train-annotations "$ANN_DIR/train_annotation.jsonl.gz" \
  --val-annotations "$ANN_DIR/validation_annotation.jsonl.gz" \
  --ablation cascade_supervised \
  --training-stage backbone_adapt \
  --initialize-from-checkpoint "$S2_CKPT" \
  --run-dir "$ADAPT_DIR" \
  --epochs "$ADAPT_TARGET_EP" \
  --batch-size 24 \
  --loader-workers 4 \
  --diagnostic-batches 0 \
  --seed 42 \
  --no-skip-validation

echo "STAGE_3A_DONE $(date -Is)"

ADAPT_CKPT="$ADAPT_DIR/best.pt"
[[ -s "$ADAPT_CKPT" ]] || ADAPT_CKPT="$ADAPT_DIR/last_epoch.pt"

# Quick val64 check on Module 2 (both repair ON & repair OFF in parallel on GPU 0 & GPU 1!)
echo "=== VAL64 CHECK ON MODULE 2 (GPU0=repair ON, GPU1=repair OFF) $(date -Is) ==="
rm -f "$OUT_EVAL"/v4_m2_val64_repair.json* "$OUT_EVAL"/v4_m2_val64_raw.json*
CUDA_VISIBLE_DEVICES=0 python -m src.sample \
  --config "$ADAPT_DIR/run_config.yaml" \
  --checkpoint "$ADAPT_CKPT" \
  --samples "$DATA_DIR/validation_inputs.jsonl.gz" \
  --reference-file "$ANN_DIR/validation_references.json.gz" \
  --output "$OUT_EVAL/v4_m2_val64_repair.json" \
  --max-samples 64 --device cuda --samples-per-input 100 --final-step-attempts 32 \
  --require-connected --bond-presence-logit-bias 0.0 --rank-by-frequency \
  --common-random-numbers --inference-mode --bf16 --skip-mces \
  --metric-workers 4 --seed 43 --no-progress > /tmp/v4_m2_val64_rep.log 2>&1 &
PID0=$!

CUDA_VISIBLE_DEVICES=1 python -m src.sample \
  --config "$ADAPT_DIR/run_config.yaml" \
  --checkpoint "$ADAPT_CKPT" \
  --samples "$DATA_DIR/validation_inputs.jsonl.gz" \
  --reference-file "$ANN_DIR/validation_references.json.gz" \
  --output "$OUT_EVAL/v4_m2_val64_raw.json" \
  --max-samples 64 --device cuda --samples-per-input 100 --final-step-attempts 32 \
  --require-connected --bond-presence-logit-bias 0.0 --rank-by-frequency \
  --common-random-numbers --inference-mode --bf16 --skip-mces \
  --no-kekulize-guided-repair --no-formula-guided-edge-repair \
  --metric-workers 4 --seed 43 --no-progress > /tmp/v4_m2_val64_raw.log 2>&1 &
PID1=$!

wait "$PID0" "$PID1"
echo "MODULE_2_VAL64_DONE $(date -Is)"

# ============================================================
# 2. Module 3: Upgraded Stage 3B (corrector_train, 8 epochs, 2x A800 DDP)
#    - Top-12 high-confidence peak filtering in map_to_parent
#    - Unfrozen local_query / parent_key / dustbin_head
#    - Liberated corrector (no_harm=0.02, lr=2e-4, t<=250)
# ============================================================
CORR_START_EP="$(python -c "import torch; print(int(torch.load('$ADAPT_CKPT', map_location='cpu', weights_only=False).get('epoch', 0)))")"
CORR_TARGET_EP=$((CORR_START_EP + 8))
echo "=== STAGE 3B (Module 3, ${CORR_START_EP} -> ${CORR_TARGET_EP}, 2x A800 DDP) $(date -Is) ==="
torchrun --standalone --nnodes=1 --nproc_per_node=2 -m src.train \
  --config "$ROOT/configs/stage3b_projection_corrector.yaml" \
  --train-annotations "$ANN_DIR/train_annotation.jsonl.gz" \
  --val-annotations "$ANN_DIR/validation_annotation.jsonl.gz" \
  --ablation cascade_supervised \
  --training-stage corrector_train \
  --initialize-from-checkpoint "$ADAPT_CKPT" \
  --run-dir "$CORR_DIR" \
  --epochs "$CORR_TARGET_EP" \
  --batch-size 16 \
  --loader-workers 4 \
  --diagnostic-batches 0 \
  --seed 42 \
  --no-skip-validation

echo "STAGE_3B_DONE $(date -Is)"

CORR_CKPT="$CORR_DIR/best.pt"
[[ -s "$CORR_CKPT" ]] || CORR_CKPT="$CORR_DIR/last_epoch.pt"

echo "=== VAL64 CHECK ON MODULE 3 (GPU0=repair ON, GPU1=repair OFF) $(date -Is) ==="
rm -f "$OUT_EVAL"/v4_m3_val64_repair.json* "$OUT_EVAL"/v4_m3_val64_raw.json*
CUDA_VISIBLE_DEVICES=0 python -m src.sample \
  --config "$CORR_DIR/run_config.yaml" \
  --checkpoint "$CORR_CKPT" \
  --samples "$DATA_DIR/validation_inputs.jsonl.gz" \
  --reference-file "$ANN_DIR/validation_references.json.gz" \
  --output "$OUT_EVAL/v4_m3_val64_repair.json" \
  --max-samples 64 --device cuda --samples-per-input 100 --final-step-attempts 32 \
  --require-connected --bond-presence-logit-bias 0.0 --rank-by-frequency \
  --common-random-numbers --inference-mode --bf16 --skip-mces \
  --metric-workers 4 --seed 43 --no-progress > /tmp/v4_m3_val64_rep.log 2>&1 &
PID0=$!

CUDA_VISIBLE_DEVICES=1 python -m src.sample \
  --config "$CORR_DIR/run_config.yaml" \
  --checkpoint "$CORR_CKPT" \
  --samples "$DATA_DIR/validation_inputs.jsonl.gz" \
  --reference-file "$ANN_DIR/validation_references.json.gz" \
  --output "$OUT_EVAL/v4_m3_val64_raw.json" \
  --max-samples 64 --device cuda --samples-per-input 100 --final-step-attempts 32 \
  --require-connected --bond-presence-logit-bias 0.0 --rank-by-frequency \
  --common-random-numbers --inference-mode --bf16 --skip-mces \
  --no-kekulize-guided-repair --no-formula-guided-edge-repair \
  --metric-workers 4 --seed 43 --no-progress > /tmp/v4_m3_val64_raw.log 2>&1 &
PID1=$!

wait "$PID0" "$PID1"
echo "ALL_V4_MODULE23_DONE $(date -Is)"
