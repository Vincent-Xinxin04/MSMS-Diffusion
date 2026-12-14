#!/usr/bin/env bash
set -euo pipefail

ROOT=/hpc2hdd/home/fye374/LDX/MSMS-Diffusion
STAGE2="$ROOT/checkpoints/decoders/fragment_reliability/02_stage2"
SOURCE="$STAGE2/latest.pt"
CFG="$STAGE2/run_config.yaml"
ANN="$ROOT/data/Processed data/NIST20_third_subset/annotation_data"
OUT="$ROOT/checkpoints/decoders/fragment_reliability"

cd "$ROOT"
source /opt/miniconda3/etc/profile.d/conda.sh
conda activate dexinliu_MSDiffusion

[[ -s "$SOURCE" && -s "$CFG" ]] || { echo 'Missing completed Stage 2 source/config' >&2; exit 2; }
[[ -s "$ANN/train_annotation.jsonl.gz" && -s "$ANN/train_references.json.gz" ]] || {
  echo 'Missing Stage 2 training annotations/references' >&2; exit 2;
}
[[ -s "$ANN/validation_annotation.jsonl.gz" ]] || {
  echo 'Missing validation annotations for post-forward diagnosis' >&2; exit 2;
}

GPU_IDS="$(nvidia-smi --query-gpu=index --format=csv,noheader | paste -sd, -)"
WORLD_SIZE="$(awk -F, '{print NF}' <<< "$GPU_IDS")"
[[ "$WORLD_SIZE" -ge 1 ]] || { echo 'No visible CUDA devices' >&2; exit 2; }
mkdir -p "$OUT/04_diagnostics"

printf 'started=%s\nsource=%s\nsource_sha256=%s\ngpus=%s\nworld_size=%s\nseed=42\nupdates_per_arm=452\n' \
  "$(date -Is)" "$SOURCE" "$(sha256sum "$SOURCE" | awk '{print $1}')" \
  "$GPU_IDS" "$WORLD_SIZE" > "$OUT/04_diagnostics/singleton_mapping_screen_manifest.txt"

run_arm() {
  local name="$1"; shift
  local run_dir="$OUT/$name"
  mkdir -p "$run_dir"
  if [[ -e "$run_dir/latest.pt" || -e "$run_dir/run_config.yaml" ]]; then
    echo "Refusing to overwrite existing arm: $run_dir" >&2
    exit 3
  fi
  local errfile="$run_dir/failure.tmp"
  local -a cmd=(python -m torch.distributed.run --standalone --nproc_per_node="$WORLD_SIZE"
    -m src.train --config "$CFG"
    --train-annotations "$ANN/train_annotation.jsonl.gz"
    --train-references "$ANN/train_references.json.gz"
    --seed 42 --epochs 13 --batch-size 32 --loader-workers 4 --prior-workers 8
    --checkpoint-every-steps 100 --diagnostic-batches 0
    --run-dir "$run_dir" --ablation cascade_supervised
    --training-stage fragment_pretrain --skip-validation
    --initialize-from-checkpoint "$SOURCE")
  if (($#)); then cmd+=(--set "$@"); fi

  printf 'start=%s time=%s source_step=5424 updates=452 gpu_ids=%s overrides=%s\n' \
    "$name" "$(date -Is)" "$GPU_IDS" "$*" \
    >> "$OUT/04_diagnostics/singleton_mapping_screen_manifest.txt"
  if ! CUDA_VISIBLE_DEVICES="$GPU_IDS" PYTHONNOUSERSITE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
      "${cmd[@]}" >/dev/null 2>"$errfile"; then
    printf 'failed=%s time=%s\n' "$name" "$(date -Is)" \
      >> "$OUT/04_diagnostics/singleton_mapping_screen_manifest.txt"
    mv "$errfile" "$run_dir/failure.txt"
    exit 1
  fi
  rm -f "$errfile"
  [[ -s "$run_dir/latest.pt" ]] || { echo "Missing checkpoint: $run_dir/latest.pt" >&2; exit 1; }
  sha256sum "$run_dir/latest.pt" > "$run_dir/checkpoint_sha256.txt"
  printf 'complete=%s time=%s\n' "$name" "$(date -Is)" \
    >> "$OUT/04_diagnostics/singleton_mapping_screen_manifest.txt"
}

audit_arm() {
  local name="$1"; local config="$OUT/$name/run_config.yaml"
  local checkpoint="$OUT/$name/latest.pt"
  local output="$OUT/04_diagnostics/${name}_validation_t100_n100.json"
  local errfile="$OUT/04_diagnostics/${name}_audit.failure.tmp"
  CUDA_VISIBLE_DEVICES="$GPU_IDS" PYTHONNOUSERSITE=1 OMP_NUM_THREADS=4 \
    python -m src.audit_fragment_evidence_quality \
      --config "$config" --checkpoint "$checkpoint" \
      --annotations "$ANN/validation_annotation.jsonl.gz" \
      --output "$output" --max-samples 100 --timestep 100 --seed 42 --device cuda:0 \
      >/dev/null 2>"$errfile" || {
        mv "$errfile" "$OUT/04_diagnostics/${name}_audit.failure.txt"
        exit 1
      }
  rm -f "$errfile"
}

run_arm 02_stage2_control_13ep model.fragment_sparse_pretraining=true \
  model.projected_edge_presence_loss_weight=0.0 model.projected_edge_type_loss_weight=0.0 \
  model.projected_edge_ranking_loss_weight=0.0
audit_arm 02_stage2_control_13ep

run_arm 02_stage2_singleton_map_13ep model.fragment_sparse_pretraining=true \
  model.projected_edge_presence_loss_weight=0.0 model.projected_edge_type_loss_weight=0.0 \
  model.projected_edge_ranking_loss_weight=0.0 \
  model.fragment_mapping_singleton_loss_enabled=true
audit_arm 02_stage2_singleton_map_13ep

printf 'completed=%s\n' "$(date -Is)" \
  >> "$OUT/04_diagnostics/singleton_mapping_screen_manifest.txt"
