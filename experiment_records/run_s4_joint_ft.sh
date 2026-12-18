#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="${PROJECT_ROOT:-/hpc2hdd/home/fye374/LDX/MSMS-Diffusion}"
S3_DIR="$ROOT/checkpoints/decoders/fragments/s3_proj_corr_12ep"
S3_CKPT="$S3_DIR/best.pt"
[[ -s "$S3_CKPT" ]] || S3_CKPT="$S3_DIR/last_epoch.pt"
TRAIN_ANN="$ROOT/data/Processed data/NIST20_third_subset/annotation_data/train_annotation.jsonl.gz"
VAL_ANN="$ROOT/data/Processed data/NIST20_third_subset/annotation_data/validation_annotation.jsonl.gz"
VAL_IN="$ROOT/data/Processed data/NIST20_third_subset/raw_data/validation_inputs.jsonl.gz"
VAL_REF="$ROOT/data/Processed data/NIST20_third_subset/annotation_data/validation_references.json.gz"

S4_DIR="$ROOT/checkpoints/decoders/fragments/s4_joint_ft"
S4_AUDIT="$ROOT/experiment_records/remote_s4_audit"

cd "$ROOT"
source /opt/miniconda3/etc/profile.d/conda.sh
conda activate dexinliu_MSDiffusion
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

free_mib="$(nvidia-smi --id=0 --query-gpu=memory.free --format=csv,noheader,nounits | tr -d '[:space:]')"
echo "START_S4 $(date -Is) commit=$(git rev-parse --short HEAD) gpu0_free_mib=$free_mib"
if [[ "$free_mib" -lt 40000 ]]; then
  echo "GPU 0 free memory ${free_mib} MiB < 40000 MiB, aborting safely." >&2
  exit 5
fi

mkdir -p "$S4_AUDIT"

S3_EPOCH="$(python -c "import torch; d=torch.load('$S3_CKPT', map_location='cpu', weights_only=False); print(int(d.get('epoch', 22)))")"
S4_TARGET_EPOCHS=$((S3_EPOCH + 3))
echo "=== STAGE 4: joint_finetune FULL UNFREEZE (3 epochs: $S3_EPOCH -> $S4_TARGET_EPOCHS) from $S3_CKPT $(date -Is) ==="

python -m src.train \
  --config "$S3_DIR/run_config.yaml" \
  --initialize-from-checkpoint "$S3_CKPT" \
  --train-annotations "$TRAIN_ANN" \
  --val-annotations "$VAL_ANN" \
  --ablation cascade_supervised \
  --training-stage joint_finetune \
  --joint-unfreeze-spectrum-encoder \
  --joint-unfreeze-base-diffusion \
  --run-dir "$S4_DIR" \
  --seed 42 \
  --epochs "$S4_TARGET_EPOCHS" \
  --batch-size 32 \
  --loader-workers 8 \
  --diagnostic-batches 0 \
  --set \
    model.fragment_message_passes=2 \
    model.fragment_local_bond_chunk=32 \
    model.fragment_local_bond_checkpoint=false \
    model.fragment_local_bond_final_activation_checkpoint=true \
    model.joint_fragment_mapping_enabled=false \
    model.signed_fragment_evidence_enabled=true \
    model.correction_trust_gate_enabled=true \
    model.correction_trust_gate_peak_count_feature_enabled=true \
    model.projected_edge_presence_loss_weight=1.0 \
    model.projected_edge_type_loss_weight=1.0 \
    model.correction_error_focus_weight=0.0 \
    model.correction_no_harm_weight=0.2 \
    model.gamma=1.0 \
    train.lr=5.0e-5 \
    train.base_diffusion_lr=1.0e-5 \
    train.encoder_lr=5.0e-6

S4_CKPT="$S4_DIR/best.pt"
[[ -s "$S4_CKPT" ]] || S4_CKPT="$S4_DIR/last_epoch.pt"
echo "=== STAGE 4 AUDITS ckpt=$S4_CKPT $(date -Is) ==="

python -m src.audit_fragment_correction \
  --config "$S4_DIR/run_config.yaml" \
  --checkpoint "$S4_CKPT" \
  --annotations "$VAL_ANN" \
  --output "$S4_AUDIT/corr_val200.json" \
  --shard-index 0 --num-shards 1 \
  --max-samples 200 --timesteps 300 100 20

echo "=== STAGE 4 PAIRED 64-SPECTRUM VALIDATION GENERATION $(date -Is) ==="
CUDA_VISIBLE_DEVICES=0 python -m src.sample \
  --config "$S4_DIR/run_config.yaml" \
  --checkpoint "$S4_CKPT" \
  --samples "$VAL_IN" \
  --reference-file "$VAL_REF" \
  --output "$S4_AUDIT/val64_samples.json" \
  --device cuda \
  --samples-per-input 100 \
  --max-samples 64 \
  --final-step-attempts 32 \
  --require-connected \
  --bond-presence-logit-bias 0.0 \
  --common-random-numbers \
  --inference-mode \
  --bf16 \
  --skip-mces \
  --metric-workers 8 \
  --seed 43 \
  --no-progress

echo "ALL_S4_DONE $(date -Is)"
