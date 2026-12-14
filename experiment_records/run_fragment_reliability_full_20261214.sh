#!/usr/bin/env bash
set -euo pipefail

ROOT=/hpc2hdd/home/fye374/LDX/MSMS-Diffusion
CFG="$ROOT/experiment_records/config_snapshots/base36_fragment_bond_reliability_20261214.yaml"
BASE36="$ROOT/checkpoints/decoders/base36/checkpoint_epoch36.pt"
SUBSET="$ROOT/data/Processed data/NIST20_third_subset"
ANNOTATIONS="$SUBSET/annotation_data"
OUT="${FRAGMENT_RUN_DIR:-$ROOT/checkpoints/decoders/fragment_reliability}"

cd "$ROOT"
source /opt/miniconda3/etc/profile.d/conda.sh
conda activate dexinliu_MSDiffusion

[[ -f "$BASE36" ]] || { echo "Missing Base36 checkpoint: $BASE36" >&2; exit 2; }
[[ -f "$CFG" ]] || { echo "Missing config: $CFG" >&2; exit 2; }
[[ -f "$ANNOTATIONS/train_annotation.jsonl.gz" ]] || { echo "Missing train annotations" >&2; exit 2; }
[[ -f "$ANNOTATIONS/train_references.json.gz" ]] || { echo "Missing train references" >&2; exit 2; }
[[ -f "$ANNOTATIONS/validation_annotation.jsonl.gz" ]] || { echo "Missing validation annotations" >&2; exit 2; }

GPU_IDS="$(nvidia-smi --query-gpu=index --format=csv,noheader | paste -sd, -)"
WORLD_SIZE="$(awk -F, '{print NF}' <<< "$GPU_IDS")"
[[ "$WORLD_SIZE" -ge 1 ]] || { echo 'No visible CUDA devices' >&2; exit 2; }
mkdir -p "$OUT"
printf 'started=%s\ncode_commit=%s\ngpus=%s\nworld_size=%s\n' \
  "$(date -Is)" "$(git rev-parse HEAD)" "$GPU_IDS" "$WORLD_SIZE" \
  >> "$OUT/stage_manifest.txt"
cp "$CFG" "$OUT/experiment_config.yaml"
sha256sum "$BASE36" "$CFG" "$ANNOTATIONS/train_annotation.jsonl.gz" \
  "$ANNOTATIONS/train_references.json.gz" "$ANNOTATIONS/validation_annotation.jsonl.gz" \
  > "$OUT/input_sha256.txt"

run_stage() {
  local stage_dir="$1" stage="$2" epochs="$3" init_kind="$4" init_path="$5"
  local errfile="$stage_dir/failure.tmp"
  mkdir -p "$stage_dir"
  if [[ -f "$stage_dir/stage_complete.txt" ]]; then
    printf '%s already complete; skip=%s\n' "$(date -Is)" "$stage_dir" >> "$OUT/stage_manifest.txt"
    return
  fi

  local -a cmd=(python -m torch.distributed.run --standalone --nproc_per_node="$WORLD_SIZE"
    -m src.train --config "$CFG"
    --train-annotations "$ANNOTATIONS/train_annotation.jsonl.gz"
    --train-references "$ANNOTATIONS/train_references.json.gz"
    --seed 42 --epochs "$epochs" --batch-size 32 --loader-workers 4
    --prior-workers 8 --checkpoint-every-steps 100 --diagnostic-batches 8
    --run-dir "$stage_dir" --ablation cascade_supervised
    --training-stage "$stage" --skip-validation)

  if [[ -f "$stage_dir/latest.pt" ]]; then
    cmd+=(--resume "$stage_dir/latest.pt")
    printf '%s resume=%s\n' "$(date -Is)" "$stage_dir/latest.pt" >> "$OUT/stage_manifest.txt"
  elif [[ "$init_kind" == base36 ]]; then
    cmd+=(--initialize-from-base "$BASE36" --use-base-encoder)
  else
    cmd+=(--initialize-from-checkpoint "$init_path")
  fi

  if [[ "$stage" == fragment_pretrain ]]; then
    cmd+=(--set model.fragment_sparse_pretraining=true
      model.projected_edge_presence_loss_weight=0.0
      model.projected_edge_type_loss_weight=0.0
      model.projected_edge_ranking_loss_weight=0.0)
  fi

  printf '%s start stage=%s epochs=%s init=%s\n' \
    "$(date -Is)" "$stage" "$epochs" "$init_path" >> "$OUT/stage_manifest.txt"
  if ! CUDA_VISIBLE_DEVICES="$GPU_IDS" PYTHONNOUSERSITE=1 OMP_NUM_THREADS=4 \
      "${cmd[@]}" >/dev/null 2>"$errfile"; then
    printf '%s failed stage=%s\n' "$(date -Is)" "$stage" >> "$OUT/stage_manifest.txt"
    mv "$errfile" "$stage_dir/failure.txt"
    exit 1
  fi
  rm -f "$errfile"
  [[ -s "$stage_dir/latest.pt" ]] || { echo "Missing latest checkpoint: $stage_dir" >&2; exit 1; }
  sha256sum "$stage_dir/latest.pt" > "$stage_dir/checkpoint_sha256.txt"
  printf '%s\n' "completed=$(date -Is)" > "$stage_dir/stage_complete.txt"
  printf '%s complete stage=%s\n' "$(date -Is)" "$stage" >> "$OUT/stage_manifest.txt"
}

audit_evidence() {
  local stage_name="$1" checkpoint="$2" output="$3"
  CUDA_VISIBLE_DEVICES="$GPU_IDS" PYTHONNOUSERSITE=1 OMP_NUM_THREADS=4 \
    python -m src.audit_fragment_evidence_quality \
      --config "$CFG" --checkpoint "$checkpoint" \
      --annotations "$ANNOTATIONS/validation_annotation.jsonl.gz" \
      --output "$output" --max-samples 100 --timestep 100 --seed 42 --device cuda:0 \
      >/dev/null 2>"$OUT/04_diagnostics/${stage_name}_evidence.failure.tmp" || {
        mv "$OUT/04_diagnostics/${stage_name}_evidence.failure.tmp" \
          "$OUT/04_diagnostics/${stage_name}_evidence.failure.txt"
        exit 1
      }
  rm -f "$OUT/04_diagnostics/${stage_name}_evidence.failure.tmp"
}

mkdir -p "$OUT/04_diagnostics"
run_stage "$OUT/02_stage2" fragment_pretrain 12 base36 "$BASE36"
audit_evidence 02_stage2 "$OUT/02_stage2/latest.pt" \
  "$OUT/04_diagnostics/02_stage2_validation_t100_n100.json"

# Epoch count is cumulative in this staged trainer: Stage 2 is epochs 1–12,
# Stage 3 continues the same run numbering through epoch 24.
run_stage "$OUT/03_stage3" projection_corrector 24 checkpoint "$OUT/02_stage2/latest.pt"
audit_evidence 03_stage3 "$OUT/03_stage3/latest.pt" \
  "$OUT/04_diagnostics/03_stage3_validation_t100_n100.json"

CUDA_VISIBLE_DEVICES="$GPU_IDS" PYTHONNOUSERSITE=1 OMP_NUM_THREADS=4 \
  python -m src.audit_fragment_correction \
    --config "$OUT/03_stage3/run_config.yaml" \
    --checkpoint "$OUT/03_stage3/latest.pt" \
    --annotations "$ANNOTATIONS/validation_annotation.jsonl.gz" \
    --output "$OUT/04_diagnostics/03_stage3_correction_t100samples.json" \
    --shard-index 0 --num-shards 1 --max-samples 100 \
    --timesteps 300 100 20 >/dev/null \
    2>"$OUT/04_diagnostics/03_stage3_correction.failure.tmp" || {
      mv "$OUT/04_diagnostics/03_stage3_correction.failure.tmp" \
        "$OUT/04_diagnostics/03_stage3_correction.failure.txt"
      exit 1
    }
rm -f "$OUT/04_diagnostics/03_stage3_correction.failure.tmp"
sha256sum "$OUT/02_stage2/latest.pt" "$OUT/03_stage3/latest.pt" \
  "$OUT/02_stage2/run_config.yaml" "$OUT/03_stage3/run_config.yaml" \
  > "$OUT/04_diagnostics/final_checkpoint_sha256.txt"
printf 'completed=%s\n' "$(date -Is)" >> "$OUT/stage_manifest.txt"
