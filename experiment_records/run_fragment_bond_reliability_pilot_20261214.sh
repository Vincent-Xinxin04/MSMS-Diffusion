#!/usr/bin/env bash
set -euo pipefail

ROOT=/hpc2hdd/home/fye374/LDX/MSMS-Diffusion
OUT="$ROOT/checkpoints/decoders/fragment_bond_reliability_20261214_pilot"
CFG="$ROOT/experiment_records/config_snapshots/base36_fragment_bond_reliability_20261214.yaml"
SUBSET="$ROOT/data/Processed data/NIST20_third_subset"
ANNOTATIONS="$SUBSET/annotation_data"
BASE36="$ROOT/checkpoints/decoders/base36/checkpoint_epoch36.pt"
GPUS=0,1

cd "$ROOT"
source /opt/miniconda3/etc/profile.d/conda.sh
conda activate dexinliu_MSDiffusion
mkdir -p "$OUT/02_fragment_branch" "$OUT/03_projection_corrector" "$OUT/04_diagnostics"
if [[ -e "$OUT/pilot_status.txt" ]]; then
  echo "Pilot output already exists: $OUT" >&2
  exit 2
fi
printf 'running\nstarted=%s\ncode_commit=%s\n' "$(date -Is)" "$(git rev-parse HEAD)" > "$OUT/pilot_status.txt"
cp "$CFG" "$OUT/experiment_config.yaml"
sha256sum "$BASE36" "$ANNOTATIONS/train_annotation.jsonl.gz" \
  "$ANNOTATIONS/train_references.json.gz" > "$OUT/input_sha256.txt"

run_stage() {
  local stage_name="$1" stage="$2" epochs="$3" source_mode="$4" source_checkpoint="$5"
  local run_dir="$OUT/$stage_name" errfile="$OUT/$stage_name.failure.tmp"
  local -a cmd=(python -m torch.distributed.run --standalone --nproc_per_node=2
    -m src.train --config "$CFG"
    --train-annotations "$ANNOTATIONS/train_annotation.jsonl.gz"
    --train-references "$ANNOTATIONS/train_references.json.gz"
    --seed 42 --epochs "$epochs" --batch-size 32 --loader-workers 4
    --prior-workers 8 --checkpoint-every-steps 100 --diagnostic-batches 8
    --max-train-batches 100 --run-dir "$run_dir"
    --ablation cascade_supervised --training-stage "$stage" --skip-validation)
  if [[ "$stage" == fragment_pretrain ]]; then
    cmd+=(--set model.fragment_sparse_pretraining=true
      model.projected_edge_presence_loss_weight=0.0
      model.projected_edge_type_loss_weight=0.0
      model.projected_edge_ranking_loss_weight=0.0)
  fi
  if [[ "$source_mode" == base ]]; then
    cmd+=(--initialize-from-base "$BASE36" --use-base-encoder)
  else
    cmd+=(--initialize-from-checkpoint "$source_checkpoint")
  fi
  printf '%s started=%s\n' "$stage_name" "$(date -Is)" >> "$OUT/pilot_status.txt"
  if ! CUDA_VISIBLE_DEVICES="$GPUS" PYTHONNOUSERSITE=1 "${cmd[@]}" \
      >/dev/null 2>"$errfile"; then
    mv "$errfile" "$run_dir/failure.txt"
    printf '%s failed=%s\n' "$stage_name" "$(date -Is)" >> "$OUT/pilot_status.txt"
    exit 1
  fi
  rm -f "$errfile"
  printf '%s completed=%s\n' "$stage_name" "$(date -Is)" >> "$OUT/pilot_status.txt"
}

run_stage 02_fragment_branch fragment_pretrain 1 base none
STAGE2="$OUT/02_fragment_branch/latest.pt"
if [[ ! -f "$STAGE2" ]]; then
  echo 'Stage 2 completed without latest.pt' > "$OUT/pilot_status.txt"
  exit 1
fi
stage2_epoch=$(python - "$STAGE2" <<'PY'
import sys, torch
print(int(torch.load(sys.argv[1], map_location="cpu", weights_only=False).get("epoch", 0)))
PY
)
run_stage 03_projection_corrector projection_corrector "$((stage2_epoch + 1))" checkpoint "$STAGE2"

for stage in 02_fragment_branch 03_projection_corrector; do
  CUDA_VISIBLE_DEVICES=0 PYTHONNOUSERSITE=1 python -m src.audit_fragment_evidence_quality \
    --config "$CFG" --checkpoint "$OUT/$stage/latest.pt" \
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

sha256sum "$OUT/02_fragment_branch/latest.pt" "$OUT/03_projection_corrector/latest.pt" \
  "$OUT/02_fragment_branch/run_config.yaml" "$OUT/03_projection_corrector/run_config.yaml" \
  > "$OUT/04_diagnostics/checkpoint_sha256.txt"
printf 'completed=%s\n' "$(date -Is)" >> "$OUT/pilot_status.txt"
