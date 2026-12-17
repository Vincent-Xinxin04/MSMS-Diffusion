#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="${PROJECT_ROOT:-/hpc2hdd/home/fye374/LDX/MSMS-Diffusion}"
BASE_CONFIG="$ROOT/checkpoints/decoders/base36/run_config.yaml"
BASE_CKPT="$ROOT/checkpoints/decoders/base36/checkpoint_epoch36.pt"
TRAIN_ANN="$ROOT/data/Processed data/NIST20_third_subset/annotation_data/train_annotation.jsonl.gz"
VAL_ANN="$ROOT/data/Processed data/NIST20_third_subset/annotation_data/validation_annotation.jsonl.gz"
VAL_IN="$ROOT/data/Processed data/NIST20_third_subset/raw_data/validation_inputs.jsonl.gz"
VAL_REF="$ROOT/data/Processed data/NIST20_third_subset/annotation_data/validation_references.json.gz"

S2_DIR="$ROOT/checkpoints/decoders/fragments/s2_frag_12ep"
S3_DIR="$ROOT/checkpoints/decoders/fragments/s3_proj_corr_12ep"
S2_AUDIT="$ROOT/experiment_records/remote_s2_audit"
S3_AUDIT="$ROOT/experiment_records/remote_s3_audit"

cd "$ROOT"
source /opt/miniconda3/etc/profile.d/conda.sh
conda activate dexinliu_MSDiffusion
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

free_mib="$(nvidia-smi --id=0 --query-gpu=memory.free --format=csv,noheader,nounits | tr -d '[:space:]')"
echo "START $(date -Is) commit=$(git rev-parse --short HEAD) gpu0_free_mib=$free_mib"
if [[ "$free_mib" -lt 40000 ]]; then
  echo "GPU 0 free memory ${free_mib} MiB < 40000 MiB, aborting safely." >&2
  exit 5
fi

mkdir -p "$S2_AUDIT" "$S3_AUDIT"

echo "=== STAGE 2: fragment_pretrain (12 epochs from Base36) $(date -Is) ==="
python -m src.train \
  --config "$BASE_CONFIG" \
  --initialize-from-base "$BASE_CKPT" \
  --use-base-encoder \
  --allow-base-prior-mismatch \
  --train-annotations "$TRAIN_ANN" \
  --val-annotations "$VAL_ANN" \
  --ablation cascade_supervised \
  --training-stage fragment_pretrain \
  --run-dir "$S2_DIR" \
  --seed 42 \
  --epochs 12 \
  --batch-size 32 \
  --loader-workers 8 \
  --diagnostic-batches 0 \
  --set \
    model.fragment_mapping_assignment=partial_sinkhorn \
    model.fragment_sparse_pretraining=true \
    model.fragment_message_passes=2 \
    model.fragment_local_bond_chunk=32 \
    model.fragment_local_bond_checkpoint=false \
    model.fragment_local_bond_final_activation_checkpoint=false \
    model.fragment_local_bond_factorized=true \
    model.fragment_stage2_projected_edge_supervision_enabled=true \
    model.signed_fragment_evidence_enabled=true \
    model.projected_edge_presence_loss_weight=1.0 \
    model.projected_edge_type_loss_weight=1.0 \
    model.fragment_local_bond_loss_weight=1.0 \
    model.fragment_local_active_loss_weight=0.5 \
    model.fragment_membership_loss_weight=1.0 \
    model.fragment_peak_time_gate_enabled=true \
    train.lr=1.5e-4

S2_CKPT="$S2_DIR/best.pt"
[[ -s "$S2_CKPT" ]] || S2_CKPT="$S2_DIR/last_epoch.pt"
echo "=== STAGE 2 AUDITS ckpt=$S2_CKPT $(date -Is) ==="

python -m src.audit_fragment_slot_graph \
  --config "$S2_DIR/run_config.yaml" \
  --checkpoint "$S2_CKPT" \
  --annotations "$VAL_ANN" \
  --output "$S2_AUDIT/slot_val512.json" \
  --split-label validation --random-samples 512 --sample-seed 43 \
  --seed 43 --timestep 100

python -m src.audit_fragment_joint_mapping \
  --config "$S2_DIR/run_config.yaml" \
  --checkpoint "$S2_CKPT" \
  --annotations "$VAL_ANN" \
  --output "$S2_AUDIT/map_val128.json" \
  --max-samples 128 --seed 42 --timestep 100

S2_EPOCH="$(python -c "import torch; d=torch.load('$S2_CKPT', map_location='cpu', weights_only=False); print(int(d.get('epoch', 12)))")"
S3_TARGET_EPOCHS=$((S2_EPOCH + 12))
echo "=== STAGE 3: projection_corrector (12 epochs: $S2_EPOCH -> $S3_TARGET_EPOCHS) $(date -Is) ==="

python -m src.train \
  --config "$S2_DIR/run_config.yaml" \
  --initialize-from-checkpoint "$S2_CKPT" \
  --train-annotations "$TRAIN_ANN" \
  --val-annotations "$VAL_ANN" \
  --ablation cascade_supervised \
  --training-stage projection_corrector \
  --run-dir "$S3_DIR" \
  --seed 42 \
  --epochs "$S3_TARGET_EPOCHS" \
  --batch-size 64 \
  --loader-workers 8 \
  --diagnostic-batches 0 \
  --set \
    model.fragment_message_passes=2 \
    model.projection_peak_chunk=16 \
    model.fragment_local_bond_chunk=16 \
    model.fragment_local_bond_checkpoint=false \
    model.fragment_local_bond_final_activation_checkpoint=false \
    model.joint_fragment_mapping_enabled=false \
    model.signed_fragment_evidence_enabled=true \
    model.correction_trust_gate_enabled=true \
    model.correction_trust_gate_peak_count_feature_enabled=true \
    model.projected_edge_presence_loss_weight=1.0 \
    model.projected_edge_type_loss_weight=1.0 \
    model.correction_error_focus_weight=0.0 \
    model.correction_no_harm_weight=0.5 \
    model.gamma=1.0 \
    train.lr=2.0e-4

S3_CKPT="$S3_DIR/best.pt"
[[ -s "$S3_CKPT" ]] || S3_CKPT="$S3_DIR/last_epoch.pt"
echo "=== STAGE 3 AUDITS ckpt=$S3_CKPT $(date -Is) ==="

python -m src.audit_fragment_correction \
  --config "$S3_DIR/run_config.yaml" \
  --checkpoint "$S3_CKPT" \
  --annotations "$VAL_ANN" \
  --output "$S3_AUDIT/corr_val200.json" \
  --shard-index 0 --num-shards 1 \
  --max-samples 200 --timesteps 300 100 20

echo "=== STAGE 3 PAIRED 64-SPECTRUM VALIDATION GENERATION $(date -Is) ==="
CUDA_VISIBLE_DEVICES=0 python -m src.sample \
  --config "$S3_DIR/run_config.yaml" \
  --checkpoint "$S3_CKPT" \
  --samples "$VAL_IN" \
  --reference-file "$VAL_REF" \
  --output "$S3_AUDIT/val64_samples.json" \
  --device cuda \
  --samples-per-input 100 \
  --max-samples 64 \
  --final-step-attempts 32 \
  --require-connected \
  --bond-presence-logit-bias 0.0 \
  --common-random-numbers \
  --inference-mode \
  --skip-mces \
  --metric-workers 8 \
  --seed 43 \
  --no-progress

echo "ALL_S2_S3_DONE $(date -Is)"
