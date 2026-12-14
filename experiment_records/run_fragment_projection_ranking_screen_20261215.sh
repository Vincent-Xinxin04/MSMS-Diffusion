#!/usr/bin/env bash
set -euo pipefail

ROOT=/hpc2hdd/home/fye374/LDX/MSMS-Diffusion
STAGE2="$ROOT/checkpoints/decoders/fragment_reliability/02_stage2"
SOURCE="$STAGE2/latest.pt"
CFG="$ROOT/checkpoints/decoders/fragment_reliability/03_stage3_epoch12_complete_pilot100/run_config.yaml"
ANN="$ROOT/data/Processed data/NIST20_third_subset/annotation_data"
OUT="$ROOT/checkpoints/decoders/fragment_reliability"

cd "$ROOT"
source /opt/miniconda3/etc/profile.d/conda.sh
conda activate dexinliu_MSDiffusion

[[ -s "$SOURCE" && -s "$CFG" ]] || { echo 'Missing Stage 2 source or Stage 3 config' >&2; exit 2; }
[[ -s "$ANN/train_annotation.jsonl.gz" && -s "$ANN/train_references.json.gz" ]] || {
  echo 'Missing Stage 3 training annotations/references' >&2; exit 2;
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
  "$GPU_IDS" "$WORLD_SIZE" > "$OUT/04_diagnostics/projection_ranking_screen_manifest.txt"

run_arm() {
  local name="$1" ranking_weight="$2"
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
    --training-stage projection_corrector --skip-validation
    --initialize-from-checkpoint "$SOURCE"
    --set "model.projected_edge_ranking_loss_weight=$ranking_weight" train.warmup_steps=5)

  printf 'start=%s time=%s source_step=5424 updates=452 gpu_ids=%s ranking_weight=%s warmup=5\n' \
    "$name" "$(date -Is)" "$GPU_IDS" "$ranking_weight" \
    >> "$OUT/04_diagnostics/projection_ranking_screen_manifest.txt"
  if ! CUDA_VISIBLE_DEVICES="$GPU_IDS" PYTHONNOUSERSITE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
      "${cmd[@]}" >/dev/null 2>"$errfile"; then
    printf 'failed=%s time=%s\n' "$name" "$(date -Is)" \
      >> "$OUT/04_diagnostics/projection_ranking_screen_manifest.txt"
    mv "$errfile" "$run_dir/failure.txt"
    exit 1
  fi
  rm -f "$errfile"
  [[ -s "$run_dir/latest.pt" ]] || { echo "Missing checkpoint: $run_dir/latest.pt" >&2; exit 1; }
  sha256sum "$run_dir/latest.pt" > "$run_dir/checkpoint_sha256.txt"
  printf 'complete=%s time=%s\n' "$name" "$(date -Is)" \
    >> "$OUT/04_diagnostics/projection_ranking_screen_manifest.txt"
}

audit_arm() {
  local name="$1"
  local run_dir="$OUT/$name"
  local errfile
  errfile="$OUT/04_diagnostics/${name}_audit.failure.tmp"
  CUDA_VISIBLE_DEVICES="$GPU_IDS" PYTHONNOUSERSITE=1 OMP_NUM_THREADS=4 \
    python -m src.audit_fragment_evidence_quality \
      --config "$run_dir/run_config.yaml" --checkpoint "$run_dir/latest.pt" \
      --annotations "$ANN/validation_annotation.jsonl.gz" \
      --output "$OUT/04_diagnostics/${name}_validation_t100_n100.json" \
      --max-samples 100 --timestep 100 --seed 42 --device cuda:0 \
      >/dev/null 2>"$errfile" || {
        mv "$errfile" "$OUT/04_diagnostics/${name}_evidence.failure.txt"
        exit 1
      }
  rm -f "$errfile"

  errfile="$OUT/04_diagnostics/${name}_correction.failure.tmp"
  CUDA_VISIBLE_DEVICES="$GPU_IDS" PYTHONNOUSERSITE=1 OMP_NUM_THREADS=4 \
    python -m src.audit_fragment_correction \
      --config "$run_dir/run_config.yaml" --checkpoint "$run_dir/latest.pt" \
      --annotations "$ANN/validation_annotation.jsonl.gz" \
      --output "$OUT/04_diagnostics/${name}_correction_t100samples.json" \
      --shard-index 0 --num-shards 1 --max-samples 100 --timesteps 300 100 20 \
      >/dev/null 2>"$errfile" || {
        mv "$errfile" "$OUT/04_diagnostics/${name}_correction.failure.txt"
        exit 1
      }
  rm -f "$errfile"
}

run_arm 03_stage3_control_13ep 0.0
audit_arm 03_stage3_control_13ep
run_arm 03_stage3_projection_rank_13ep 0.1
audit_arm 03_stage3_projection_rank_13ep

printf 'completed=%s\n' "$(date -Is)" \
  >> "$OUT/04_diagnostics/projection_ranking_screen_manifest.txt"
