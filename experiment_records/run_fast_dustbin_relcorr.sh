#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="${PROJECT_ROOT:-/hpc2hdd/home/fye374/LDX/MSMS-Diffusion}"
S2_BASE="$ROOT/checkpoints/decoders/fragments/s2_frag_12ep/best.pt"
TRAIN_ANN="$ROOT/data/Processed data/NIST20_third_subset/annotation_data/train_annotation.jsonl.gz"
VAL_ANN="$ROOT/data/Processed data/NIST20_third_subset/annotation_data/validation_annotation.jsonl.gz"
VAL_IN="$ROOT/data/Processed data/NIST20_third_subset/raw_data/validation_inputs.jsonl.gz"
VAL_REF="$ROOT/data/Processed data/NIST20_third_subset/annotation_data/validation_references.json.gz"

S2_OUT="$ROOT/checkpoints/decoders/fragments/s2_dustbin_3ep"
S3_OUT="$ROOT/checkpoints/decoders/fragments/s3_relcorr_4ep"
AUDIT_OUT="$ROOT/experiment_records/remote_relcorr_fast"

cd "$ROOT"
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PATH="/hpc2hdd/home/fye374/.conda/envs/dexinliu_MSDiffusion/bin:$PATH"

free_mib="$(nvidia-smi --id=0 --query-gpu=memory.free --format=csv,noheader,nounits | tr -d '[:space:]')"
echo "START_FAST_RELCORR $(date -Is) commit=$(git rev-parse --short HEAD) gpu0_free_mib=$free_mib"
if [[ "$free_mib" -lt 45000 ]]; then
  echo "GPU 0 free memory ${free_mib} MiB < 45000 MiB, aborting safely." >&2
  exit 5
fi

mkdir -p "$S2_OUT" "$S3_OUT" "$AUDIT_OUT"

if [[ -s "$S2_OUT/best.pt" && -s "$AUDIT_OUT/map_val128.json" ]]; then
  echo "=== STEP 1 ALREADY COMPLETE (reusing $S2_OUT/best.pt) $(date -Is) ==="
else
  S2_START_EP="$(python -c "import torch; print(int(torch.load('$S2_BASE', map_location='cpu', weights_only=False).get('epoch', 0)))")"
  S2_TARGET_EP=$((S2_START_EP + 3))
  echo "=== STEP 1: STAGE 2 DUSTBIN + ATOM + RANKING CALIBRATION (3 ep: ${S2_START_EP} -> ${S2_TARGET_EP}) $(date -Is) ==="
  CUDA_VISIBLE_DEVICES=0 python -m src.train \
    --config "$ROOT/checkpoints/decoders/fragments/s2_frag_12ep/run_config.yaml" \
    --train-annotations "$TRAIN_ANN" \
    --val-annotations "$VAL_ANN" \
    --ablation cascade_supervised \
    --training-stage fragment_pretrain \
    --initialize-from-checkpoint "$S2_BASE" \
    --run-dir "$S2_OUT" \
    --epochs "$S2_TARGET_EP" \
    --batch-size 32 \
    --loader-workers 8 \
    --set \
      train.lr=1.0e-4 \
      model.fragment_sparse_pretraining=true \
      model.fragment_message_passes=2 \
      model.fragment_local_bond_chunk=32 \
      model.fragment_local_bond_checkpoint=false \
      model.fragment_local_bond_final_activation_checkpoint=false \
      model.fragment_stage2_projected_edge_supervision_enabled=true \
      model.signed_fragment_evidence_enabled=true \
      model.fragment_mapping_assignment=partial_sinkhorn \
      model.fragment_mapping_sinkhorn_iterations=8 \
      model.fragment_learnable_dustbin_enabled=true \
      model.fragment_mapping_unmatched_supervision_enabled=true \
      model.fragment_peak_presence_loss_weight=0.3 \
      model.fragment_local_atom_type_loss_weight=0.5 \
      model.projected_edge_ranking_loss_weight=0.2 \
      model.projected_edge_presence_loss_weight=1.0 \
      model.projected_edge_type_loss_weight=1.0 \
      model.fragment_local_bond_loss_weight=1.0

  S2_CKPT="$S2_OUT/best.pt"
  [[ -s "$S2_CKPT" ]] || S2_CKPT="$S2_OUT/last_epoch.pt"
  echo "=== STEP 1 AUDIT: 128-SPECTRUM MAPPING & DUSTBIN CALIBRATION $(date -Is) ==="
  CUDA_VISIBLE_DEVICES=0 python -m src.audit_fragment_joint_mapping \
    --config "$S2_OUT/run_config.yaml" \
    --checkpoint "$S2_CKPT" \
    --annotations "$VAL_ANN" \
    --output "$AUDIT_OUT/map_val128.json" \
    --max-samples 128 --timestep 100 --seed 42
fi

S2_CKPT="$S2_OUT/best.pt"
[[ -s "$S2_CKPT" ]] || S2_CKPT="$S2_OUT/last_epoch.pt"

S3_START_EP="$(python -c "import torch; print(int(torch.load('$S2_CKPT', map_location='cpu', weights_only=False).get('epoch', 0)))")"
S3_TARGET_EP=$((S3_START_EP + 4))
echo "=== STEP 2: STAGE 3 RELATIONAL EDGE CORRECTOR (4 ep: ${S3_START_EP} -> ${S3_TARGET_EP}) $(date -Is) ==="
CUDA_VISIBLE_DEVICES=0 python -m src.train \
  --config "$S2_OUT/run_config.yaml" \
  --train-annotations "$TRAIN_ANN" \
  --val-annotations "$VAL_ANN" \
  --ablation cascade_supervised \
  --training-stage projection_corrector \
  --initialize-from-checkpoint "$S2_CKPT" \
  --run-dir "$S3_OUT" \
  --epochs "$S3_TARGET_EP" \
  --batch-size 32 \
  --loader-workers 8 \
  --set \
    train.lr=2.0e-4 \
    model.projection_peak_chunk=16 \
    model.joint_fragment_mapping_enabled=false \
    model.signed_fragment_evidence_enabled=true \
    model.fragment_mapping_assignment=partial_sinkhorn \
    model.fragment_mapping_sinkhorn_iterations=8 \
    model.fragment_learnable_dustbin_enabled=true \
    model.fragment_mapping_unmatched_supervision_enabled=true \
    model.projected_edge_ranking_loss_weight=0.2 \
    model.edge_corrector_relational_enabled=true \
    model.edge_corrector_tri_rank=32 \
    model.correction_trust_gate_enabled=true \
    model.correction_trust_gate_peak_count_feature_enabled=true \
    model.correction_error_focus_weight=0.0 \
    model.correction_no_harm_weight=0.1 \
    model.gamma=0.75

S3_CKPT="$S3_OUT/best.pt"
[[ -s "$S3_CKPT" ]] || S3_CKPT="$S3_OUT/last_epoch.pt"
echo "=== STEP 2 AUDIT: 200-SPECTRUM CORRECTION AUDIT $(date -Is) ==="
CUDA_VISIBLE_DEVICES=0 python -m src.audit_fragment_correction \
  --config "$S3_OUT/run_config.yaml" \
  --checkpoint "$S3_CKPT" \
  --annotations "$VAL_ANN" \
  --output "$AUDIT_OUT/corr_val200.json" \
  --shard-index 0 --num-shards 1 \
  --max-samples 200 --timesteps 300 100 20

echo "=== STEP 2 PAIRED 64-SPECTRUM VALIDATION GENERATION $(date -Is) ==="
rm -f "$AUDIT_OUT"/val64_samples.json*
CUDA_VISIBLE_DEVICES=0 python -m src.sample \
  --config "$S3_OUT/run_config.yaml" \
  --checkpoint "$S3_CKPT" \
  --samples "$VAL_IN" \
  --reference-file "$VAL_REF" \
  --output "$AUDIT_OUT/val64_samples.json" \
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

echo "ALL_FAST_RELCORR_DONE $(date -Is)"
