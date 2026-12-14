#!/usr/bin/env bash
set -euo pipefail

ROOT=/hpc2hdd/home/fye374/LDX/MSMS-Diffusion
OUT="$ROOT/checkpoints/decoders/fragment_bond_reliability_20261214_pilot"
CFG="$ROOT/experiment_records/config_snapshots/base36_fragment_bond_reliability_20261214.yaml"
SUBSET="$ROOT/data/Processed data/NIST20_third_subset"
ANNOTATIONS="$SUBSET/annotation_data"
STAGE2="$OUT/02_fragment_branch/latest.pt"
STAGE3="$OUT/03_projection_corrector_learned_trust"

cd "$ROOT"
source /opt/miniconda3/etc/profile.d/conda.sh
conda activate dexinliu_MSDiffusion
mkdir -p "$STAGE3" "$OUT/04_diagnostics"
if [[ ! -f "$STAGE2" ]]; then
  echo "Missing completed Stage 2 checkpoint: $STAGE2" >&2
  exit 2
fi
printf 'started=%s\nsource_stage2=%s\ncode_commit=%s\n' \
  "$(date -Is)" "$STAGE2" "$(git rev-parse HEAD)" \
  > "$STAGE3/stage_manifest.txt"

errfile="$STAGE3/failure.tmp"
if ! CUDA_VISIBLE_DEVICES=0,1 PYTHONNOUSERSITE=1 \
  python -m torch.distributed.run --standalone --nproc_per_node=2 -m src.train \
  --config "$CFG" \
  --train-annotations "$ANNOTATIONS/train_annotation.jsonl.gz" \
  --train-references "$ANNOTATIONS/train_references.json.gz" \
  --seed 42 --epochs 2 --batch-size 32 --loader-workers 4 --prior-workers 8 \
  --checkpoint-every-steps 100 --diagnostic-batches 8 --max-train-batches 100 \
  --run-dir "$STAGE3" --ablation cascade_supervised \
  --training-stage projection_corrector --skip-validation \
  --initialize-from-checkpoint "$STAGE2" \
  >/dev/null 2>"$errfile"; then
  mv "$errfile" "$STAGE3/failure.txt"
  printf 'failed=%s\n' "$(date -Is)" >> "$STAGE3/stage_manifest.txt"
  exit 1
fi
rm -f "$errfile"
printf 'completed=%s\n' "$(date -Is)" >> "$STAGE3/stage_manifest.txt"

for stage_pair in \
  "02_fragment_branch $OUT/02_fragment_branch/latest.pt" \
  "03_projection_corrector_learned_trust $STAGE3/latest.pt"; do
  read -r stage checkpoint <<< "$stage_pair"
  CUDA_VISIBLE_DEVICES=0 PYTHONNOUSERSITE=1 python -m src.audit_fragment_evidence_quality \
    --config "$CFG" --checkpoint "$checkpoint" \
    --annotations "$ANNOTATIONS/validation_annotation.jsonl.gz" \
    --output "$OUT/04_diagnostics/${stage}_validation_t100_n100.json" \
    --max-samples 100 --timestep 100 --seed 42 --device cuda:0 \
    >/dev/null 2>"$OUT/04_diagnostics/${stage}_audit.failure.tmp" || {
      mv "$OUT/04_diagnostics/${stage}_audit.failure.tmp" \
        "$OUT/04_diagnostics/${stage}_audit.failure.txt"
      exit 1
    }
  rm -f "$OUT/04_diagnostics/${stage}_audit.failure.tmp"
done

sha256sum "$STAGE2" "$STAGE3/latest.pt" \
  "$STAGE3/run_config.yaml" > "$OUT/04_diagnostics/retry_checkpoint_sha256.txt"
printf 'pilot_retry_completed=%s\n' "$(date -Is)" >> "$OUT/pilot_status.txt"
