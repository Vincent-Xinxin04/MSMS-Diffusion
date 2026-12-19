#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="${PROJECT_ROOT:-/hpc2hdd/home/fye374/LDX/MSMS-Diffusion}"
BASE36="$ROOT/checkpoints/decoders/base36/checkpoint_epoch36.pt"
TRAIN_ANN="$ROOT/data/Processed data/NIST20_third_subset/annotation_data/train_annotation.jsonl.gz"
VAL_ANN="$ROOT/data/Processed data/NIST20_third_subset/annotation_data/validation_annotation.jsonl.gz"
VAL_IN="$ROOT/data/Processed data/NIST20_third_subset/raw_data/validation_inputs.jsonl.gz"
VAL_REF="$ROOT/data/Processed data/NIST20_third_subset/annotation_data/validation_references.json.gz"

S2_OUT="$ROOT/checkpoints/decoders/fragments/v3_s2_12ep"
ADAPT_OUT="$ROOT/checkpoints/decoders/fragments/v3_adapt_6ep"
CORR_OUT="$ROOT/checkpoints/decoders/fragments/v3_corr_6ep"
AUDIT_OUT="$ROOT/experiment_records/remote_v3_pipeline"

cd "$ROOT"
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PATH="/hpc2hdd/home/fye374/.conda/envs/dexinliu_MSDiffusion/bin:$PATH"

free_mib="$(nvidia-smi --id=0 --query-gpu=memory.free --format=csv,noheader,nounits | tr -d '[:space:]')"
echo "START_V3_DECOUPLED_PIPELINE $(date -Is) commit=$(git rev-parse --short HEAD) gpu0_free_mib=$free_mib"
if [[ "$free_mib" -lt 32000 ]]; then
  echo "GPU 0 free memory ${free_mib} MiB < 32000 MiB, aborting safely." >&2
  exit 5
fi

mkdir -p "$S2_OUT" "$ADAPT_OUT" "$CORR_OUT" "$AUDIT_OUT"

echo "=== V3 STAGE A (LINKS 1+2): 12-EPOCH FRAGMENT PRETRAIN FROM BASE36 $(date -Is) ==="
CUDA_VISIBLE_DEVICES=0 python -m src.train \
  --config configs/config.yaml \
  --train-annotations "$TRAIN_ANN" \
  --val-annotations "$VAL_ANN" \
  --ablation cascade_supervised \
  --training-stage fragment_pretrain \
  --initialize-from-base "$BASE36" \
  --use-base-encoder \
  --allow-base-prior-mismatch \
  --run-dir "$S2_OUT" \
  --seed 42 \
  --epochs 12 \
  --batch-size 40 \
  --loader-workers 8 \
  --diagnostic-batches 0 \
  --set \
    train.lr=1.5e-4

S2_CKPT="$S2_OUT/best.pt"
[[ -s "$S2_CKPT" ]] || S2_CKPT="$S2_OUT/last_epoch.pt"

echo "=== V3 STAGE A AUDITS (512 SLOT + 128 MAPPING/DUSTBIN) $(date -Is) ==="
CUDA_VISIBLE_DEVICES=0 python -m src.audit_fragment_slot_graph \
  --config "$S2_OUT/run_config.yaml" \
  --checkpoint "$S2_CKPT" \
  --annotations "$VAL_ANN" \
  --output "$AUDIT_OUT/s2_slot_val512.json" \
  --random-samples 512 --timestep 100 --seed 43

CUDA_VISIBLE_DEVICES=0 python -m src.audit_fragment_joint_mapping \
  --config "$S2_OUT/run_config.yaml" \
  --checkpoint "$S2_CKPT" \
  --annotations "$VAL_ANN" \
  --output "$AUDIT_OUT/s2_map_val128.json" \
  --max-samples 128 --timestep 100 --seed 42

ADAPT_START_EP="$(python -c "import torch; print(int(torch.load('$S2_CKPT', map_location='cpu', weights_only=False).get('epoch', 0)))")"
ADAPT_TARGET_EP=$((ADAPT_START_EP + 6))
echo "=== V3 STAGE B (LINK 3): 6-EPOCH DECOUPLED BACKBONE ADAPT (${ADAPT_START_EP} -> ${ADAPT_TARGET_EP}) $(date -Is) ==="
CUDA_VISIBLE_DEVICES=0 python -m src.train \
  --config configs/config.yaml \
  --train-annotations "$TRAIN_ANN" \
  --val-annotations "$VAL_ANN" \
  --ablation cascade_supervised \
  --training-stage backbone_adapt \
  --initialize-from-checkpoint "$S2_CKPT" \
  --run-dir "$ADAPT_OUT" \
  --seed 42 \
  --epochs "$ADAPT_TARGET_EP" \
  --batch-size 48 \
  --loader-workers 8 \
  --diagnostic-batches 0 \
  --set \
    train.lr=2.0e-4 \
    model.backbone_adapt_fragment_weight=0.05

ADAPT_CKPT="$ADAPT_OUT/best.pt"
[[ -s "$ADAPT_CKPT" ]] || ADAPT_CKPT="$ADAPT_OUT/last_epoch.pt"

echo "=== V3 STAGE B AUDITS (PURE UPGRADED BACKBONE: 200 SINGLE-STEP + 64 VAL) $(date -Is) ==="
CUDA_VISIBLE_DEVICES=0 python -m src.audit_fragment_correction \
  --config "$ADAPT_OUT/run_config.yaml" \
  --checkpoint "$ADAPT_CKPT" \
  --annotations "$VAL_ANN" \
  --output "$AUDIT_OUT/adapt_corr_val200.json" \
  --shard-index 0 --num-shards 1 \
  --max-samples 200 --timesteps 300 100 20

rm -f "$AUDIT_OUT"/adapt_val64_samples.json*
CUDA_VISIBLE_DEVICES=0 python -m src.sample \
  --config "$ADAPT_OUT/run_config.yaml" \
  --checkpoint "$ADAPT_CKPT" \
  --samples "$VAL_IN" \
  --reference-file "$VAL_REF" \
  --output "$AUDIT_OUT/adapt_val64_samples.json" \
  --device cuda \
  --samples-per-input 100 \
  --max-samples 64 \
  --final-step-attempts 32 \
  --require-connected \
  --bond-presence-logit-bias 0.0 \
  --rank-by-frequency \
  --common-random-numbers \
  --inference-mode \
  --bf16 \
  --skip-mces \
  --metric-workers 8 \
  --seed 43 \
  --no-progress

CORR_START_EP="$(python -c "import torch; print(int(torch.load('$ADAPT_CKPT', map_location='cpu', weights_only=False).get('epoch', 0)))")"
CORR_TARGET_EP=$((CORR_START_EP + 6))
echo "=== V3 STAGE C (LINK 4): 6-EPOCH DECOUPLED LOW-NOISE CORRECTOR (${CORR_START_EP} -> ${CORR_TARGET_EP}) $(date -Is) ==="
CUDA_VISIBLE_DEVICES=0 python -m src.train \
  --config configs/config.yaml \
  --train-annotations "$TRAIN_ANN" \
  --val-annotations "$VAL_ANN" \
  --ablation cascade_supervised \
  --training-stage corrector_train \
  --initialize-from-checkpoint "$ADAPT_CKPT" \
  --run-dir "$CORR_OUT" \
  --seed 42 \
  --epochs "$CORR_TARGET_EP" \
  --batch-size 32 \
  --loader-workers 8 \
  --diagnostic-batches 0 \
  --set \
    train.lr=2.0e-4 \
    model.gamma=1.0 \
    model.correction_no_harm_weight=0.2

CORR_CKPT="$CORR_OUT/best.pt"
[[ -s "$CORR_CKPT" ]] || CORR_CKPT="$CORR_OUT/last_epoch.pt"

echo "=== V3 STAGE C AUDITS (FULL PIPELINE: 200 CORRECTION + 64 VAL) $(date -Is) ==="
CUDA_VISIBLE_DEVICES=0 python -m src.audit_fragment_correction \
  --config "$CORR_OUT/run_config.yaml" \
  --checkpoint "$CORR_CKPT" \
  --annotations "$VAL_ANN" \
  --output "$AUDIT_OUT/final_corr_val200.json" \
  --shard-index 0 --num-shards 1 \
  --max-samples 200 --timesteps 300 100 20

rm -f "$AUDIT_OUT"/final_val64_samples.json*
CUDA_VISIBLE_DEVICES=0 python -m src.sample \
  --config "$CORR_OUT/run_config.yaml" \
  --checkpoint "$CORR_CKPT" \
  --samples "$VAL_IN" \
  --reference-file "$VAL_REF" \
  --output "$AUDIT_OUT/final_val64_samples.json" \
  --device cuda \
  --samples-per-input 100 \
  --max-samples 64 \
  --final-step-attempts 32 \
  --require-connected \
  --bond-presence-logit-bias 0.0 \
  --rank-by-frequency \
  --common-random-numbers \
  --inference-mode \
  --bf16 \
  --skip-mces \
  --metric-workers 8 \
  --seed 43 \
  --no-progress

echo "ALL_V3_DECOUPLED_PIPELINE_DONE $(date -Is)"
