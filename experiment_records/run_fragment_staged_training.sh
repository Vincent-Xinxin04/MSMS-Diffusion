#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="/hpc2hdd/home/fye374/LDX/MSMS-Diffusion"
FIRST_ARG="${1:-}"
if [[ "$FIRST_ARG" == "--continue-joint" ]]; then
  ACTION="--continue-joint"
  RUN_ID="${2:?Usage: $0 --continue-joint RUN_ID UNFREEZE_ENCODER UNFREEZE_DIFFUSION}"
  BASE36_MODE="continue"
  JOINT_UNFREEZE_ENCODER="${3:-false}"
  JOINT_UNFREEZE_DIFFUSION="${4:-false}"
  WORKER_FLAG="${5:-}"
elif [[ -z "$FIRST_ARG" || "$FIRST_ARG" == "start" ]]; then
  ACTION="start"
  if [[ "$FIRST_ARG" == "start" ]]; then
    RUN_ID="${2:-$(date +%Y%m%d_%H%M%S)}"
    BASE36_MODE="${3:-existing}"
    JOINT_UNFREEZE_ENCODER="${4:-false}"
    JOINT_UNFREEZE_DIFFUSION="${5:-false}"
    WORKER_FLAG="${6:-}"
  else
    RUN_ID="$(date +%Y%m%d_%H%M%S)"
    BASE36_MODE="existing"
    JOINT_UNFREEZE_ENCODER="false"
    JOINT_UNFREEZE_DIFFUSION="false"
    WORKER_FLAG=""
  fi
else
  # Backward-compatible shorthand: script RUN_ID [BASE36_MODE].
  ACTION="start"
  RUN_ID="$FIRST_ARG"
  BASE36_MODE="${2:-existing}"            # train | existing; reuse the locked Base36 by default
  JOINT_UNFREEZE_ENCODER="${3:-false}"
  JOINT_UNFREEZE_DIFFUSION="${4:-false}"
  WORKER_FLAG="${5:-}"
fi
GPUS="${GPUS:-0,1}"
SEED=42
IFS=',' read -r -a GPU_IDS <<< "$GPUS"
GPU_COUNT="${#GPU_IDS[@]}"
OUT="$ROOT/checkpoints/decoders/fragment_pipeline_${RUN_ID}"
CFG="$ROOT/experiment_records/config_snapshots/base36_fragment_staged_20261213.yaml"
BASE36_CFG="$ROOT/configs/config.yaml"
SUBSET="$ROOT/data/Processed data/NIST20_third_subset"
RAW="$SUBSET/raw_data"
ANNOTATIONS="$SUBSET/annotation_data"
ENCODER="$ROOT/checkpoints/encoders/pretrained_rebuild_batch512/best.pt"
EXISTING_BASE36="$ROOT/checkpoints/decoders/base36/checkpoint_epoch36.pt"
BASE36_EVAL_CFG="$(dirname "$EXISTING_BASE36")/run_config.yaml"

if [[ "$BASE36_MODE" != "train" && "$BASE36_MODE" != "existing" ]]; then
  if [[ "$BASE36_MODE" != "continue" ]]; then
    echo "BASE36_MODE must be train, existing, or continuation mode" >&2
    exit 2
  fi
fi
if [[ "$ACTION" != "start" && "$ACTION" != "--continue-joint" ]]; then
  echo "Action must be start or --continue-joint" >&2
  exit 2
fi
for value in "$JOINT_UNFREEZE_ENCODER" "$JOINT_UNFREEZE_DIFFUSION"; do
  if [[ "$value" != "true" && "$value" != "false" ]]; then
    echo "Joint unfreeze options must be true or false" >&2
    exit 2
  fi
done

# Detach the complete pipeline from the SSH shell. All output stays inside this
# experiment directory; the script never creates or writes a top-level logs/.
if [[ "$WORKER_FLAG" != "--worker" ]]; then
  if [[ "$ACTION" == "--continue-joint" ]]; then
    if [[ ! -f "$OUT/pipeline_status.txt" ]] || \
       [[ "$(cat "$OUT/pipeline_status.txt")" != "awaiting_joint_finetune_decision" ]]; then
      echo "Pipeline is not awaiting a joint-finetune decision: $OUT" >&2
      exit 4
    fi
  else
    mkdir -p "$OUT"
    if [[ -n "$(find "$OUT" -mindepth 1 -maxdepth 1 -print -quit)" ]]; then
      echo "Refusing to overwrite non-empty experiment directory: $OUT" >&2
      exit 4
    fi
  fi
  SCRIPT_PATH="$ROOT/experiment_records/run_fragment_staged_training.sh"
  if [[ "$ACTION" == "--continue-joint" ]]; then
    nohup bash "$SCRIPT_PATH" --continue-joint "$RUN_ID" \
      "$JOINT_UNFREEZE_ENCODER" "$JOINT_UNFREEZE_DIFFUSION" --worker \
      > "$OUT/joint_finetune_console.txt" 2>&1 < /dev/null &
  else
    nohup bash "$SCRIPT_PATH" start "$RUN_ID" "$BASE36_MODE" \
      "$JOINT_UNFREEZE_ENCODER" "$JOINT_UNFREEZE_DIFFUSION" --worker \
      > "$OUT/pipeline_console.txt" 2>&1 < /dev/null &
  fi
  echo "$!" > "$OUT/launcher.pid"
  echo "Started detached four-stage pipeline: $OUT (PID $(cat "$OUT/launcher.pid"))"
  exit 0
fi

cd "$ROOT"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate dexinliu_MSDiffusion
export PYTHONNOUSERSITE=1

if [[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -E '[0-9]' || true)" ]]; then
  echo "Refusing to start: a GPU compute process is already using an available GPU." >&2
  exit 3
fi
if [[ ! -f "$CFG" ]]; then
  echo "Missing fragment config." >&2
  exit 5
fi
if [[ "$BASE36_MODE" == "train" && ! -f "$BASE36_CFG" ]]; then
  echo "Missing explicit Base36 config: $BASE36_CFG" >&2
  exit 5
fi
if [[ "$BASE36_MODE" == "existing" && ! -f "$BASE36_EVAL_CFG" ]]; then
  echo "Missing saved Base36 evaluation config: $BASE36_EVAL_CFG" >&2
  exit 5
fi
if [[ "$ACTION" == "start" ]]; then
  if [[ ! -f "$EXISTING_BASE36" || ! -f "$BASE36_EVAL_CFG" ]]; then
    echo "The preserved Base36 checkpoint and its run_config.yaml are required for paired evaluation." >&2
    exit 5
  fi
  if [[ "$BASE36_MODE" == "train" && ! -f "$ENCODER" ]]; then
    echo "Missing pretrained spectrum encoder: $ENCODER" >&2
    exit 5
  fi
  mkdir -p "$OUT"
  git rev-parse HEAD > "$OUT/code_commit.txt"
  sha256sum "$CFG" "$RAW/train.json" "$RAW/validation.json" \
    "$ANNOTATIONS/train_annotation.jsonl.gz" \
    "$ANNOTATIONS/train_references.json.gz" \
    "$RAW/test_inputs.jsonl.gz" \
    "$ANNOTATIONS/test_references.json.gz" > "$OUT/input_sha256.txt"
  if [[ "$BASE36_MODE" == "train" ]]; then
    sha256sum "$BASE36_CFG" "$ENCODER" >> "$OUT/input_sha256.txt"
  else
    sha256sum "$BASE36_EVAL_CFG" "$EXISTING_BASE36" >> "$OUT/input_sha256.txt"
  fi
  nvidia-smi -q > "$OUT/gpu_before.txt"
  date -Is > "$OUT/pipeline_started.txt"
  printf 'running\n' > "$OUT/pipeline_status.txt"
  printf 'base36_mode=%s\n' "$BASE36_MODE" > "$OUT/pipeline_plan.txt"
  printf 'gpus=%s\n' "$GPUS" >> "$OUT/pipeline_plan.txt"
  printf 'seed=%s\n' "$SEED" >> "$OUT/pipeline_plan.txt"
  printf 'fragment_config=%s\n' "$CFG" >> "$OUT/pipeline_plan.txt"
  if [[ "$BASE36_MODE" == "train" ]]; then
    printf 'base36_config=%s\n' "$BASE36_CFG" >> "$OUT/pipeline_plan.txt"
    if [[ "$GPU_COUNT" -ne 8 ]]; then
      printf 'base36_gpu_layout_warning=historical continuation used 8 GPUs; this run requests %s GPU(s)\n' "$GPU_COUNT" >> "$OUT/pipeline_plan.txt"
    fi
  fi
else
  BASE36_CKPT="$EXISTING_BASE36"
  stage3_ckpt="$OUT/03_projection_corrector/latest.pt"
  if [[ ! -f "$stage3_ckpt" ]]; then
    echo "Missing stage-three checkpoint: $stage3_ckpt" >&2
    exit 5
  fi
  printf 'joint_finetune_running\n' > "$OUT/pipeline_status.txt"
  printf 'joint_unfreeze_spectrum_encoder=%s\n' "$JOINT_UNFREEZE_ENCODER" >> "$OUT/pipeline_plan.txt"
  printf 'joint_unfreeze_base_diffusion=%s\n' "$JOINT_UNFREEZE_DIFFUSION" >> "$OUT/pipeline_plan.txt"
fi

fail_pipeline() {
  local code=$?
  printf 'failed_exit_code=%s\n' "$code" > "$OUT/pipeline_status.txt"
  date -Is > "$OUT/pipeline_failed.txt"
  exit "$code"
}
trap fail_pipeline ERR

if [[ "$BASE36_MODE" == "train" ]]; then
  BASE36_DIR="$OUT/01_base36"
  if [[ -e "$BASE36_DIR" ]]; then
    echo "Refusing to overwrite Base36 output: $BASE36_DIR" >&2
    exit 4
  fi
  mkdir -p "$BASE36_DIR"
  base36_args=(
    --gpus "${GPU_IDS[@]}"
    --encoder-checkpoint "$ENCODER"
    --train-data "$RAW/train.json"
    --val-data "$RAW/validation.json"
    --train-references "$ANNOTATIONS/train_references.json.gz"
    --val-references "$ANNOTATIONS/validation_references.json.gz"
    --output-dir "$BASE36_DIR"
    --config "$BASE36_CFG"
    --seed 42
    --loader-workers 2
  )
  printf 'command=python -m src.reproduce_base36 ' > "$BASE36_DIR/stage_manifest.txt"
  printf '%q ' "${base36_args[@]}" >> "$BASE36_DIR/stage_manifest.txt"
  printf '\nconfig_sha256=' >> "$BASE36_DIR/stage_manifest.txt"
  sha256sum "$BASE36_CFG" >> "$BASE36_DIR/stage_manifest.txt"
  printf '\nstarted=%s\n' "$(date -Is)" >> "$BASE36_DIR/stage_manifest.txt"
  PYTHONNOUSERSITE=1 python -m src.reproduce_base36 "${base36_args[@]}" \
    > "$BASE36_DIR/console.txt" 2>&1
  BASE36_CKPT="$BASE36_DIR/joint36/latest.pt"
  if [[ ! -f "$BASE36_CKPT" ]]; then
    echo "Base36 reproduction finished without joint36/latest.pt" >&2
    exit 6
  fi
  printf 'finished=%s\n' "$(date -Is)" >> "$BASE36_DIR/stage_manifest.txt"
else
  BASE36_CKPT="$EXISTING_BASE36"
  if [[ ! -f "$BASE36_CKPT" ]]; then
    echo "Existing Base36 checkpoint not found: $BASE36_CKPT" >&2
    exit 5
  fi
  mkdir -p "$OUT/01_base36"
  printf 'source_checkpoint=%s\n' "$BASE36_CKPT" > "$OUT/01_base36/stage_manifest.txt"
fi
sha256sum "$BASE36_CKPT" > "$OUT/01_base36/base36_checkpoint_sha256.txt"
printf 'completed\tbase36\t%s\n' "$(date -Is)" >> "$OUT/completed_stages.tsv"

epoch_from_checkpoint() {
  PYTHONNOUSERSITE=1 python -c \
    'import sys,torch; print(int(torch.load(sys.argv[1],map_location="cpu",weights_only=False)["epoch"]))' \
    "$1"
}

run_fragment_stage() {
  local name="$1" stage="$2" target_epoch="$3" source_mode="$4" source_ckpt="${5:-}"
  local stage_dir="$OUT/$name"
  mkdir -p "$stage_dir"
  if [[ -n "$(find "$stage_dir" -mindepth 1 -maxdepth 1 -print -quit)" ]]; then
    echo "Refusing to overwrite non-empty stage: $stage_dir" >&2
    return 4
  fi
  {
    echo "stage=$stage"
    echo "target_epochs=$target_epoch"
    echo "source_checkpoint=${source_ckpt:-$BASE36_CKPT}"
    echo "started=$(date -Is)"
    if [[ -n "$source_ckpt" ]]; then sha256sum "$source_ckpt"; fi
  } > "$stage_dir/stage_manifest.txt"

  local -a command=(python -m torch.distributed.run --standalone
    --nproc_per_node="$GPU_COUNT" -m src.train
    --config "$CFG"
    --train-annotations "$ANNOTATIONS/train_annotation.jsonl.gz"
    --train-references "$ANNOTATIONS/train_references.json.gz"
    --seed "$SEED"
    --epochs "$target_epoch"
    --batch-size 32
    --loader-workers 4
    --prior-workers 8
    --checkpoint-every-steps 100
    --diagnostic-batches 8
    --run-dir "$stage_dir"
    --ablation cascade_supervised
    --training-stage "$stage"
    --skip-validation)

  if [[ "$stage" == "fragment_pretrain" ]]; then
    command+=(--set
      model.fragment_sparse_pretraining=true
      model.projected_edge_presence_loss_weight=0.0
      model.projected_edge_type_loss_weight=0.0
      model.projected_edge_ranking_loss_weight=0.0)
  fi
  if [[ "$stage" == "joint_finetune" ]]; then
    [[ "$JOINT_UNFREEZE_ENCODER" == "true" ]] && command+=(--joint-unfreeze-spectrum-encoder)
    [[ "$JOINT_UNFREEZE_DIFFUSION" == "true" ]] && command+=(--joint-unfreeze-base-diffusion)
  fi
  if [[ "$source_mode" == "base" ]]; then
    command+=(--initialize-from-base "$BASE36_CKPT" --use-base-encoder)
  else
    command+=(--initialize-from-checkpoint "$source_ckpt")
  fi

  {
    printf 'command='
    printf '%q ' "${command[@]}"
    printf '\n'
  } >> "$stage_dir/stage_manifest.txt"
  CUDA_VISIBLE_DEVICES="$GPUS" PYTHONNOUSERSITE=1 \
    "${command[@]}" > "$stage_dir/console.txt" 2>&1
  local exit_code=$?
  printf 'finished=%s\nexit_code=%s\n' "$(date -Is)" "$exit_code" >> "$stage_dir/stage_manifest.txt"
  if [[ "$exit_code" -ne 0 ]]; then
    printf '%s\t%s\n' "$stage" "$exit_code" >> "$OUT/failed_stages.tsv"
    return "$exit_code"
  fi
  for checkpoint in best.pt latest.pt last_epoch.pt; do
    [[ -f "$stage_dir/$checkpoint" ]] && sha256sum "$stage_dir/$checkpoint" >> "$stage_dir/stage_manifest.txt"
  done
  printf 'completed\t%s\t%s\n' "$stage" "$(date -Is)" >> "$OUT/completed_stages.tsv"
}

# Stage 1 (when requested) is the complete Base36 recipe above. Stage 2 and 3
# train fragment evidence, then parent projection plus correction.
if [[ "$ACTION" == "start" ]]; then
  if ! run_fragment_stage 02_fragment_branch fragment_pretrain 12 base; then
    printf 'stopped_after_fragment_branch_failure\n' > "$OUT/pipeline_status.txt"
    exit 1
  fi
  stage2_ckpt="$OUT/02_fragment_branch/latest.pt"
  e2=$(epoch_from_checkpoint "$stage2_ckpt")

  if ! run_fragment_stage 03_projection_corrector projection_corrector "$((e2 + 12))" checkpoint "$stage2_ckpt"; then
    printf 'stopped_after_projection_corrector_failure\n' > "$OUT/pipeline_status.txt"
    exit 1
  fi
  stage3_ckpt="$OUT/03_projection_corrector/latest.pt"
  EVAL_DIR="$OUT/03_test_evaluation"
  mkdir -p "$EVAL_DIR"
  if [[ "$GPU_COUNT" -lt 2 ]]; then
    echo "Paired Base36/stage-3 evaluation requires at least two GPUs." >&2
    exit 7
  fi
  BASE36_TEST_OUT="$EVAL_DIR/base36_test_samples.json"
  FRAGMENT_TEST_OUT="$EVAL_DIR/fragment_stage3_test_samples.json"
  cat > "$EVAL_DIR/evaluation_manifest.txt" <<EOF
protocol=paired_full_test_sampling
seed=$SEED
samples_per_input=100
final_step_attempts=32
require_connected=true
formula_guided_edge_repair=false
bond_presence_logit_bias=0
condition_encoding_mode=cached_single_condition_expanded
mces=skipped
historical_base36_hits_top1_top5_top10=17/49/66
base36_config=$BASE36_EVAL_CFG
base36_checkpoint=$EXISTING_BASE36
fragment_config=$OUT/03_projection_corrector/run_config.yaml
fragment_checkpoint=$stage3_ckpt
EOF
  sha256sum "$BASE36_EVAL_CFG" "$EXISTING_BASE36" \
    "$OUT/03_projection_corrector/run_config.yaml" "$stage3_ckpt" \
    "$RAW/test_inputs.jsonl.gz" "$ANNOTATIONS/test_references.json.gz" \
    "$ROOT/experiment_records/base36_17_49_66_annotation_pairs_20261201.json" \
    >> "$EVAL_DIR/evaluation_manifest.txt"
  printf 'started=%s\n' "$(date -Is)" >> "$EVAL_DIR/evaluation_manifest.txt"
  common_eval_args=(
    --samples "$RAW/test_inputs.jsonl.gz"
    --reference-file "$ANNOTATIONS/test_references.json.gz"
    --seed "$SEED" --samples-per-input 100 --final-step-attempts 32
    --bond-presence-logit-bias 0 --require-connected
    --skip-mces --metric-workers 8 --no-progress
  )
  CUDA_VISIBLE_DEVICES="${GPU_IDS[0]}" PYTHONNOUSERSITE=1 \
    python -u -m src.sample --config "$BASE36_EVAL_CFG" \
      --checkpoint "$EXISTING_BASE36" --output "$BASE36_TEST_OUT" \
      --device cuda "${common_eval_args[@]}" \
      > "$EVAL_DIR/base36_console.txt" 2>&1 &
  base36_eval_pid=$!
  CUDA_VISIBLE_DEVICES="${GPU_IDS[1]}" PYTHONNOUSERSITE=1 \
    python -u -m src.sample --config "$OUT/03_projection_corrector/run_config.yaml" \
      --checkpoint "$stage3_ckpt" --output "$FRAGMENT_TEST_OUT" \
      --device cuda "${common_eval_args[@]}" \
      > "$EVAL_DIR/fragment_console.txt" 2>&1 &
  fragment_eval_pid=$!
  base36_eval_status=0
  fragment_eval_status=0
  wait "$base36_eval_pid" || base36_eval_status=$?
  wait "$fragment_eval_pid" || fragment_eval_status=$?
  if [[ "$base36_eval_status" -ne 0 || "$fragment_eval_status" -ne 0 ]]; then
    printf 'base36_exit_code=%s\nfragment_exit_code=%s\n' \
      "$base36_eval_status" "$fragment_eval_status" \
      >> "$EVAL_DIR/evaluation_manifest.txt"
    exit 7
  fi
  python -u -m src.paired_candidate_audit \
    --control "$BASE36_TEST_OUT" --treatment "$FRAGMENT_TEST_OUT" \
    --historical-reference "$ROOT/experiment_records/base36_17_49_66_annotation_pairs_20261201.json" \
    --output "$EVAL_DIR/paired_accuracy_vs_base36.json" \
    > "$EVAL_DIR/paired_audit_console.txt" 2>&1
  printf 'finished=%s\n' "$(date -Is)" >> "$EVAL_DIR/evaluation_manifest.txt"
  printf 'awaiting_joint_finetune_decision\n' > "$OUT/pipeline_status.txt"
  date -Is > "$OUT/stage3_finished.txt"
  cat > "$OUT/joint_finetune_decision.txt" <<EOF
Stage 3 and its full test evaluation are complete. Compare the saved metrics to the locked Base36 (17/49/66) before choosing whether stage 4 should unfreeze either Base36 module.
To start stage 4 with Base36 frozen:
  bash experiment_records/run_fragment_staged_training.sh --continue-joint $RUN_ID false false
To unfreeze only the spectrum encoder:
  bash experiment_records/run_fragment_staged_training.sh --continue-joint $RUN_ID true false
To unfreeze only the Base diffusion backbone:
  bash experiment_records/run_fragment_staged_training.sh --continue-joint $RUN_ID false true
To unfreeze both:
  bash experiment_records/run_fragment_staged_training.sh --continue-joint $RUN_ID true true
EOF
  exit 0
fi

# Stage 4 is a deliberate continuation after stage-three results are reviewed.
e3=$(epoch_from_checkpoint "$stage3_ckpt")
if ! run_fragment_stage 04_joint_finetune joint_finetune "$((e3 + 4))" checkpoint "$stage3_ckpt"; then
  printf 'stopped_after_joint_finetune_failure\n' > "$OUT/pipeline_status.txt"
  exit 1
fi

date -Is > "$OUT/pipeline_finished.txt"
printf 'completed\n' > "$OUT/pipeline_status.txt"
