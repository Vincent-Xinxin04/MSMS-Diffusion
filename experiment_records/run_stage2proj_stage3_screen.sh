#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="${PROJECT_ROOT:-/hpc2hdd/home/fye374/LDX/MSMS-Diffusion}"
EXP="${EXPERIMENT_DIR:-$ROOT/checkpoints/decoders/fragments/stage2proj}"
STAGE3="$EXP/03stage3"
DATA="$ROOT/data/Processed data/NIST20_third_subset/annotation_data"
TRAIN="$DATA/train_annotation.jsonl.gz"
TRAIN_REF="$DATA/train_references.json.gz"
VAL="$DATA/validation_annotation.jsonl.gz"

cd "$ROOT"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate dexinliu_MSDiffusion
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4

mapfile -t GPU_IDS < <(nvidia-smi --query-gpu=index --format=csv,noheader | sed 's/[[:space:]]//g')
if [[ "${#GPU_IDS[@]}" -ne 2 ]]; then
  echo "Expected two GPUs; found ${#GPU_IDS[@]}" >&2
  exit 2
fi
GPUS="$(IFS=,; echo "${GPU_IDS[*]}")"

for path in \
  "$EXP/control/latest.pt" "$EXP/control/run_config.yaml" \
  "$EXP/treatment/latest.pt" "$EXP/treatment/run_config.yaml" \
  "$TRAIN" "$TRAIN_REF" "$VAL"; do
  [[ -s "$path" ]] || { echo "Missing input: $path" >&2; exit 3; }
done

if [[ -e "$STAGE3" ]] && [[ -n "$(find "$STAGE3" -mindepth 1 -maxdepth 1 -print -quit)" ]]; then
  echo "Refusing to overwrite existing Stage-3 screen: $STAGE3" >&2
  exit 4
fi
mkdir -p "$STAGE3"
STATUS="$STAGE3/status.txt"
mark() { printf '%s\t%s\n' "$(date -Is)" "$1" >> "$STATUS"; }
failure_trap() {
  local code=$?
  mark "failed_exit=$code"
  exit "$code"
}
trap failure_trap ERR

{
  printf 'code_commit=%s\ngpus=%s\nseed=42\n' "$(git rev-parse HEAD)" "$GPUS"
  printf 'stage2_control_sha256=%s\n' "$(sha256sum "$EXP/control/latest.pt" | awk '{print $1}')"
  printf 'stage2_treatment_sha256=%s\n' "$(sha256sum "$EXP/treatment/latest.pt" | awk '{print $1}')"
  printf 'train_annotations_sha256=%s\ntrain_references_sha256=%s\nvalidation_annotations_sha256=%s\n' \
    "$(sha256sum "$TRAIN" | awk '{print $1}')" \
    "$(sha256sum "$TRAIN_REF" | awk '{print $1}')" \
    "$(sha256sum "$VAL" | awk '{print $1}')"
  printf 'stage3_updates_per_arm=80\nbatch_size_per_gpu=32\neffective_batch_size=64\n'
  printf 'precision=BF16\ntraining_stage=projection_corrector\nvalidation_selection=false\n'
} > "$STAGE3/manifest.txt"

run_arm() {
  local arm="$1"
  local parent="$EXP/$arm/latest.pt"
  local config="$EXP/$arm/run_config.yaml"
  local out="$STAGE3/$arm"
  if [[ -s "$out/finished.txt" ]]; then
    mark "reused_completed_$arm"
    return
  fi
  if [[ -e "$out" ]] && [[ -n "$(find "$out" -mindepth 1 -maxdepth 1 -print -quit)" ]]; then
    echo "Refusing to overwrite existing/incomplete arm: $out" >&2
    return 4
  fi
  mkdir -p "$out"
  printf 'arm=%s\nparent=%s\nparent_sha256=%s\nstarted=%s\n' \
    "$arm" "$parent" "$(sha256sum "$parent" | awk '{print $1}')" "$(date -Is)" \
    > "$out/manifest.txt"
  local err_file
  err_file="$(mktemp)"
  mark "started_$arm"
  if ! CUDA_VISIBLE_DEVICES="$GPUS" python -m torch.distributed.run --standalone \
      --nproc_per_node=2 -m src.train \
      --config "$config" \
      --train-annotations "$TRAIN" --train-references "$TRAIN_REF" \
      --seed 42 --epochs 14 --batch-size 32 \
      --loader-workers 4 --prior-workers 8 \
      --checkpoint-every-steps 25 --diagnostic-batches 4 \
      --max-train-batches 80 --run-dir "$out" \
      --ablation cascade_supervised --training-stage projection_corrector \
      --skip-validation --initialize-from-checkpoint "$parent" \
      --set train.warmup_steps=50 \
        model.projected_edge_presence_loss_weight=0.5 \
        model.projected_edge_type_loss_weight=0.5 \
        model.projected_edge_presence_loss_scope=annotation_pairs \
        model.projected_edge_ranking_loss_weight=0.0 \
      >/dev/null 2>"$err_file"; then
    tail -n 80 "$err_file" > "$out/FAILURE.txt"
    rm -f "$err_file"
    return 1
  fi
  rm -f "$err_file"
  python - "$out/latest.pt" "$out/run_config.yaml" <<'PY'
import sys, torch
checkpoint, config = sys.argv[1:]
state = torch.load(checkpoint, map_location="cpu", weights_only=False)
if int(state.get("epoch", -1)) != 14:
    raise SystemExit(f"Expected cumulative epoch 14, got {state.get('epoch')}")
if int(state.get("global_step", -1)) != 5956:
    raise SystemExit(f"Expected global step 5956, got {state.get('global_step')}")
PY
  sha256sum "$out/latest.pt" "$out/run_config.yaml" >> "$out/manifest.txt"
  printf 'finished=%s\n' "$(date -Is)" > "$out/finished.txt"
  mark "completed_$arm"
}

run_arm control
run_arm treatment

mark "training_pair_complete"
sha256sum "$STAGE3/control/latest.pt" "$STAGE3/treatment/latest.pt" >> "$STAGE3/manifest.txt"

audit_arm() {
  local arm="$1" gpu="$2"
  CUDA_VISIBLE_DEVICES="$gpu" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
    python -m src.audit_fragment_correction \
      --config "$STAGE3/$arm/run_config.yaml" \
      --checkpoint "$STAGE3/$arm/latest.pt" --annotations "$VAL" \
      --output "$STAGE3/${arm}_correction_100.json" \
      --shard-index 0 --num-shards 1 --max-samples 100 \
      --timesteps 300 100 20 >/dev/null
}
audit_arm control "${GPU_IDS[0]}" & audit0=$!
audit_arm treatment "${GPU_IDS[1]}" & audit1=$!
wait "$audit0"
wait "$audit1"
mark "correction_audits_complete"

sha256sum "$STAGE3/control_correction_100.json" \
  "$STAGE3/treatment_correction_100.json" >> "$STAGE3/manifest.txt"
mark "screen_complete"
