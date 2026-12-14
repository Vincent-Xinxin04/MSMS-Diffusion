#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="/hpc2hdd/home/fye374/LDX/MSMS-Diffusion"
RUN_ID="${1:?Usage: $0 RUN_ID}"
RESUME="${2:-}"
OUT="$ROOT/checkpoints/decoders/fragment_opt_${RUN_ID}"
GPUS="${GPUS:-$(nvidia-smi --query-gpu=index --format=csv,noheader | paste -sd, -)}"
IFS=',' read -r -a GPU_IDS <<< "$GPUS"
GPU_COUNT="${#GPU_IDS[@]}"
BASE="$ROOT/checkpoints/decoders/base36/checkpoint_epoch36.pt"
OLD_STAGE2="$ROOT/checkpoints/decoders/fragment_pipeline_20261214_stage2_stage3_diag/02_fragment_branch/latest.pt"
OLD_STAGE2_CFG="$ROOT/checkpoints/decoders/fragment_pipeline_20261214_stage2_stage3_diag/02_fragment_branch/run_config.yaml"
VAL="$ROOT/data/Processed data/NIST20_third_subset/annotation_data/validation_annotation.jsonl.gz"
TRAIN="$ROOT/data/Processed data/NIST20_third_subset/annotation_data/train_annotation.jsonl.gz"
TRAIN_REF="$ROOT/data/Processed data/NIST20_third_subset/annotation_data/train_references.json.gz"

if [[ "$RESUME" == "--resume" ]]; then
  [[ -d "$OUT/00_screen" ]] || { echo "Cannot resume missing screen: $OUT" >&2; exit 4; }
elif [[ -e "$OUT" ]]; then
  echo "Refusing to overwrite existing experiment: $OUT" >&2
  exit 4
fi
for path in "$BASE" "$OLD_STAGE2" "$OLD_STAGE2_CFG" "$TRAIN" "$TRAIN_REF" "$VAL"; do
  [[ -f "$path" ]] || { echo "Missing required input: $path" >&2; exit 5; }
done
if [[ "$GPU_COUNT" -lt 2 ]]; then
  echo "This paired screen requires both available GPUs; selected: $GPUS" >&2
  exit 6
fi
mkdir -p "$OUT/00_screen"
SCREEN="$OUT/00_screen"
STATUS="$OUT/status.txt"
write_status() { printf '%s\t%s\n' "$(date -Is)" "$1" >> "$STATUS"; }
fail_screen() { local code=$?; write_status "failed_exit_code=$code"; exit "$code"; }
trap fail_screen ERR

cd "$ROOT"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate dexinliu_MSDiffusion
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=4

if [[ "$RESUME" == "--resume" ]]; then
  write_status "screen_resumed"
else
{
  printf 'run_id=%s\ncode_commit=%s\ngpus=%s\nseed=42\n' "$RUN_ID" "$(git rev-parse HEAD)" "$GPUS"
  printf 'screen_updates_per_arm=80\nper_gpu_batch=32\nprecision=BF16\n'
  printf 'stage2_parent=%s\nstage2_parent_sha256=%s\n' "$OLD_STAGE2" "$(sha256sum "$OLD_STAGE2" | awk '{print $1}')"
  printf 'base36=%s\nbase36_sha256=%s\n' "$BASE" "$(sha256sum "$BASE" | awk '{print $1}')"
  sha256sum "$TRAIN" "$TRAIN_REF" "$VAL"
} > "$SCREEN/manifest.txt"
write_status "screen_started"
fi

run_train() {
  local name="$1" cfg="$2" parent="$3" target_epoch="$4" training_stage="$5"
  local max_batches="$6"; shift 6
  local stage_dir="$SCREEN/$name"
  if [[ "$RESUME" == "--resume" && -f "$stage_dir/manifest.txt" ]] \
    && grep -q '^finished=' "$stage_dir/manifest.txt"; then
    write_status "reused_completed_$name"
    return 0
  fi
  if [[ "$RESUME" == "--resume" && -d "$stage_dir" ]] \
    && [[ -n "$(find "$stage_dir" -mindepth 1 -maxdepth 1 -print -quit)" ]]; then
    echo "Refusing to overwrite incomplete screen arm: $stage_dir" >&2
    return 4
  fi
  mkdir -p "$stage_dir"
  local -a command=(python -m torch.distributed.run --standalone
    --nproc_per_node="$GPU_COUNT" -m src.train
    --config "$cfg"
    --train-annotations "$TRAIN"
    --train-references "$TRAIN_REF"
    --seed 42 --epochs "$target_epoch" --batch-size 32
    --loader-workers 4 --prior-workers 8
    --checkpoint-every-steps 100 --diagnostic-batches 4
    --max-train-batches "$max_batches"
    --run-dir "$stage_dir"
    --ablation cascade_supervised --training-stage "$training_stage"
    --skip-validation --initialize-from-checkpoint "$parent")
  if (($#)); then command+=(--set "$@"); fi
  printf 'stage=%s\n' "$name" > "$stage_dir/manifest.txt"
  printf 'started=%s\nparent=%s\nparent_sha256=%s\n' "$(date -Is)" "$parent" "$(sha256sum "$parent" | awk '{print $1}')" >> "$stage_dir/manifest.txt"
  printf 'command=' >> "$stage_dir/manifest.txt"
  printf '%q ' "${command[@]}" >> "$stage_dir/manifest.txt"
  printf '\n' >> "$stage_dir/manifest.txt"
  CUDA_VISIBLE_DEVICES="$GPUS" PYTHONNOUSERSITE=1 OMP_NUM_THREADS=4 "${command[@]}" > /dev/null 2>&1
  python - "$stage_dir/latest.pt" "$target_epoch" <<'PY'
import sys, torch
path, target = sys.argv[1], int(sys.argv[2])
state = torch.load(path, map_location='cpu', weights_only=False)
if int(state.get('epoch', -1)) != target:
    raise SystemExit(f"checkpoint epoch mismatch: {state.get('epoch')} != {target}")
PY
  sha256sum "$stage_dir/latest.pt" "$stage_dir/run_config.yaml" >> "$stage_dir/manifest.txt"
  printf 'finished=%s\n' "$(date -Is)" >> "$stage_dir/manifest.txt"
  write_status "completed_$name"
}

run_resume_train() {
  local name="$1" cfg="$2" parent="$3" target_epoch="$4" max_batches="$5"
  local stage_dir="$SCREEN/$name"
  if [[ "$RESUME" == "--resume" && -f "$stage_dir/manifest.txt" ]] \
    && grep -q '^finished=' "$stage_dir/manifest.txt"; then
    write_status "reused_completed_$name"
    return 0
  fi
  if [[ -d "$stage_dir" ]] \
    && [[ -n "$(find "$stage_dir" -mindepth 1 -maxdepth 1 -print -quit)" ]]; then
    echo "Refusing to overwrite incomplete screen continuation: $stage_dir" >&2
    return 4
  fi
  mkdir -p "$stage_dir"
  cp "$parent" "$stage_dir/resume_input.pt"
  local -a command=(python -m torch.distributed.run --standalone
    --nproc_per_node="$GPU_COUNT" -m src.train
    --config "$cfg"
    --train-annotations "$TRAIN"
    --train-references "$TRAIN_REF"
    --seed 42 --epochs "$target_epoch" --batch-size 32
    --loader-workers 4 --prior-workers 8
    --checkpoint-every-steps 200 --diagnostic-batches 4
    --max-train-batches "$max_batches"
    --run-dir "$stage_dir"
    --ablation cascade_supervised --training-stage fragment_pretrain
    --skip-validation --resume "$stage_dir/resume_input.pt")
  printf 'stage=%s\nstarted=%s\nsource_checkpoint=%s\nsource_sha256=%s\n' \
    "$name" "$(date -Is)" "$parent" "$(sha256sum "$parent" | awk '{print $1}')" \
    > "$stage_dir/manifest.txt"
  printf 'command=' >> "$stage_dir/manifest.txt"
  printf '%q ' "${command[@]}" >> "$stage_dir/manifest.txt"
  printf '\n' >> "$stage_dir/manifest.txt"
  CUDA_VISIBLE_DEVICES="$GPUS" PYTHONNOUSERSITE=1 OMP_NUM_THREADS=4 "${command[@]}" > /dev/null 2>&1
  python - "$stage_dir/latest.pt" "$target_epoch" <<'PY'
import sys, torch
path, target = sys.argv[1], int(sys.argv[2])
state = torch.load(path, map_location='cpu', weights_only=False)
if int(state.get('epoch', -1)) != target:
    raise SystemExit(f"checkpoint epoch mismatch: {state.get('epoch')} != {target}")
PY
  sha256sum "$stage_dir/latest.pt" "$stage_dir/run_config.yaml" >> "$stage_dir/manifest.txt"
  printf 'finished=%s\n' "$(date -Is)" >> "$stage_dir/manifest.txt"
  write_status "completed_$name"
}

run_evidence_audit_pair() {
  local left_name="$1" right_name="$2" left_checkpoint="$3" right_checkpoint="$4"
  local left_config="$5" right_config="$6" label="$7"
  local left_output="$SCREEN/$left_name/validation_evidence_100.json"
  local right_output="$SCREEN/$right_name/validation_evidence_100.json"
  if [[ -f "$left_output" && -f "$right_output" ]]; then
    write_status "reused_completed_$label"
    return 0
  fi
  CUDA_VISIBLE_DEVICES="${GPU_IDS[0]}" PYTHONNOUSERSITE=1 OMP_NUM_THREADS=4 \
    python -m src.audit_fragment_evidence_quality \
      --config "$left_config" --checkpoint "$left_checkpoint" --annotations "$VAL" \
      --output "$left_output" --max-samples 100 --timestep 100 --seed 42 --device cuda:0 > /dev/null 2>&1 &
  local audit0=$!
  CUDA_VISIBLE_DEVICES="${GPU_IDS[1]}" PYTHONNOUSERSITE=1 OMP_NUM_THREADS=4 \
    python -m src.audit_fragment_evidence_quality \
      --config "$right_config" --checkpoint "$right_checkpoint" --annotations "$VAL" \
      --output "$right_output" --max-samples 100 --timestep 100 --seed 42 --device cuda:0 > /dev/null 2>&1 &
  local audit1=$!
  wait "$audit0"
  wait "$audit1"
  write_status "completed_$label"
}

write_status "stage2_control_running"
run_train 02_stage2_control "$OLD_STAGE2_CFG" "$OLD_STAGE2" 13 fragment_pretrain 80 \
  model.fragment_sparse_pretraining=true \
  model.projected_edge_presence_loss_weight=0.0 \
  model.projected_edge_type_loss_weight=0.0 \
  model.projected_edge_ranking_loss_weight=0.0 \
  model.fragment_local_atom_type_loss_weight=0.0 \
  model.fragment_mapping_singleton_loss_enabled=false

write_status "stage2_atom_mapping_running"
run_train 02_stage2_atom_mapping "$OLD_STAGE2_CFG" "$OLD_STAGE2" 13 fragment_pretrain 80 \
  model.fragment_sparse_pretraining=true \
  model.projected_edge_presence_loss_weight=0.0 \
  model.projected_edge_type_loss_weight=0.0 \
  model.projected_edge_ranking_loss_weight=0.0 \
  model.fragment_local_atom_type_loss_weight=0.25 \
  model.fragment_mapping_singleton_loss_enabled=true

write_status "stage2_validation_audits_running"
if [[ -f "$SCREEN/02_stage2_control/validation_evidence_100.json" \
  && -f "$SCREEN/02_stage2_atom_mapping/validation_evidence_100.json" ]]; then
  write_status "reused_completed_stage2_validation_audits"
else
CUDA_VISIBLE_DEVICES="${GPU_IDS[0]}" PYTHONNOUSERSITE=1 OMP_NUM_THREADS=4 \
  python -m src.audit_fragment_evidence_quality \
    --config "$SCREEN/02_stage2_control/run_config.yaml" \
    --checkpoint "$SCREEN/02_stage2_control/latest.pt" --annotations "$VAL" \
    --output "$SCREEN/02_stage2_control/validation_evidence_100.json" \
    --max-samples 100 --timestep 100 --seed 42 --device cuda:0 > /dev/null 2>&1 &
AUDIT0=$!
CUDA_VISIBLE_DEVICES="${GPU_IDS[1]}" PYTHONNOUSERSITE=1 OMP_NUM_THREADS=4 \
  python -m src.audit_fragment_evidence_quality \
    --config "$SCREEN/02_stage2_atom_mapping/run_config.yaml" \
    --checkpoint "$SCREEN/02_stage2_atom_mapping/latest.pt" --annotations "$VAL" \
    --output "$SCREEN/02_stage2_atom_mapping/validation_evidence_100.json" \
    --max-samples 100 --timestep 100 --seed 42 --device cuda:0 > /dev/null 2>&1 &
AUDIT1=$!
wait "$AUDIT0"
wait "$AUDIT1"
write_status "completed_stage2_validation_audits"
fi

write_status "mapping_confidence_ablation_running"
mkdir -p "$SCREEN/03_mapping_top4" "$SCREEN/03_mapping_top1"
cp "$SCREEN/02_stage2_atom_mapping/run_config.yaml" "$SCREEN/03_mapping_top4/run_config.yaml"
python - "$SCREEN/02_stage2_atom_mapping/run_config.yaml" \
  "$SCREEN/03_mapping_top1/run_config.yaml" <<'PY'
import sys, yaml
source, target = sys.argv[1:]
config = yaml.safe_load(open(source, encoding='utf-8'))
config['model']['mapping_topk'] = 1
with open(target, 'w', encoding='utf-8') as stream:
    yaml.safe_dump(config, stream, allow_unicode=True, sort_keys=False)
PY
if [[ -f "$SCREEN/03_mapping_top4/validation_evidence_100.json" \
  && -f "$SCREEN/03_mapping_top1/validation_evidence_100.json" ]]; then
  write_status "reused_completed_mapping_confidence_ablation"
else
CUDA_VISIBLE_DEVICES="${GPU_IDS[0]}" PYTHONNOUSERSITE=1 OMP_NUM_THREADS=4 \
  python -m src.audit_fragment_evidence_quality \
    --config "$SCREEN/03_mapping_top4/run_config.yaml" \
    --checkpoint "$SCREEN/02_stage2_atom_mapping/latest.pt" --annotations "$VAL" \
    --output "$SCREEN/03_mapping_top4/validation_evidence_100.json" \
    --max-samples 100 --timestep 100 --seed 42 --device cuda:0 > /dev/null 2>&1 &
AUDIT0=$!
CUDA_VISIBLE_DEVICES="${GPU_IDS[1]}" PYTHONNOUSERSITE=1 OMP_NUM_THREADS=4 \
  python -m src.audit_fragment_evidence_quality \
    --config "$SCREEN/03_mapping_top1/run_config.yaml" \
    --checkpoint "$SCREEN/02_stage2_atom_mapping/latest.pt" --annotations "$VAL" \
    --output "$SCREEN/03_mapping_top1/validation_evidence_100.json" \
    --max-samples 100 --timestep 100 --seed 42 --device cuda:0 > /dev/null 2>&1 &
AUDIT1=$!
wait "$AUDIT0"
wait "$AUDIT1"
write_status "completed_mapping_confidence_ablation"
fi

# Continue from the 80-update pilot's epoch-boundary checkpoint for one full
# additional epoch. The loader has 451 batches; max_train_batches is an
# absolute batch index, and resume preserves optimizer and RNG state.
write_status "stage2_one_epoch_extension_running"
run_resume_train 02_stage2_control_epoch1 "$SCREEN/02_stage2_control/run_config.yaml" \
  "$SCREEN/02_stage2_control/latest.pt" 14 451
run_resume_train 02_stage2_atom_mapping_epoch1 "$SCREEN/02_stage2_atom_mapping/run_config.yaml" \
  "$SCREEN/02_stage2_atom_mapping/latest.pt" 14 451

write_status "stage2_one_epoch_validation_running"
run_evidence_audit_pair 02_stage2_control_epoch1 02_stage2_atom_mapping_epoch1 \
  "$SCREEN/02_stage2_control_epoch1/latest.pt" \
  "$SCREEN/02_stage2_atom_mapping_epoch1/latest.pt" \
  "$SCREEN/02_stage2_control_epoch1/run_config.yaml" \
  "$SCREEN/02_stage2_atom_mapping_epoch1/run_config.yaml" \
  stage2_one_epoch_validation

write_status "mapping_top2_top3_running"
mkdir -p "$SCREEN/03_mapping_top2" "$SCREEN/03_mapping_top3" "$SCREEN/03_mapping_top4_epoch1"
python - "$SCREEN/02_stage2_atom_mapping_epoch1/run_config.yaml" \
  "$SCREEN/03_mapping_top2/run_config.yaml" 2 \
  "$SCREEN/03_mapping_top3/run_config.yaml" 3 \
  "$SCREEN/03_mapping_top4_epoch1/run_config.yaml" 4 <<'PY'
import sys, yaml
source = sys.argv[1]
args = sys.argv[2:]
config = yaml.safe_load(open(source, encoding='utf-8'))
for target, value in zip(args[0::2], args[1::2]):
    config['model']['mapping_topk'] = int(value)
    with open(target, 'w', encoding='utf-8') as stream:
        yaml.safe_dump(config, stream, allow_unicode=True, sort_keys=False)
PY
run_evidence_audit_pair 03_mapping_top2 03_mapping_top3 \
  "$SCREEN/02_stage2_atom_mapping_epoch1/latest.pt" \
  "$SCREEN/02_stage2_atom_mapping_epoch1/latest.pt" \
  "$SCREEN/03_mapping_top2/run_config.yaml" \
  "$SCREEN/03_mapping_top3/run_config.yaml" \
  mapping_top2_top3
CUDA_VISIBLE_DEVICES="${GPU_IDS[0]}" PYTHONNOUSERSITE=1 OMP_NUM_THREADS=4 \
  python -m src.audit_fragment_evidence_quality \
    --config "$SCREEN/03_mapping_top4_epoch1/run_config.yaml" \
    --checkpoint "$SCREEN/02_stage2_atom_mapping_epoch1/latest.pt" --annotations "$VAL" \
    --output "$SCREEN/03_mapping_top4_epoch1/validation_evidence_100.json" \
    --max-samples 100 --timestep 100 --seed 42 --device cuda:0 > /dev/null 2>&1

write_status "stage3_epoch1_projection_control_running"
run_train 03_stage3_epoch1_projection_control "$SCREEN/02_stage2_atom_mapping_epoch1/run_config.yaml" \
  "$SCREEN/02_stage2_atom_mapping_epoch1/latest.pt" 15 projection_corrector 80 \
  model.projected_edge_presence_loss_weight=0.5 \
  model.projected_edge_type_loss_weight=0.5 \
  model.projected_edge_presence_loss_scope=annotation_pairs \
  model.projected_edge_ranking_loss_weight=0.0

write_status "stage3_epoch1_projection_rank_running"
run_train 03_stage3_epoch1_projection_rank "$SCREEN/02_stage2_atom_mapping_epoch1/run_config.yaml" \
  "$SCREEN/02_stage2_atom_mapping_epoch1/latest.pt" 15 projection_corrector 80 \
  model.projected_edge_presence_loss_weight=0.5 \
  model.projected_edge_type_loss_weight=0.5 \
  model.projected_edge_presence_loss_scope=annotation_pairs \
  model.projected_edge_ranking_loss_weight=0.1

write_status "stage3_validation_audits_running"
if [[ -f "$SCREEN/03_stage3_epoch1_projection_control/validation_correction_100.json" \
  && -f "$SCREEN/03_stage3_epoch1_projection_rank/validation_correction_100.json" ]]; then
  write_status "reused_completed_stage3_validation_audits"
else
CUDA_VISIBLE_DEVICES="${GPU_IDS[0]}" PYTHONNOUSERSITE=1 OMP_NUM_THREADS=4 \
  python -m src.audit_fragment_correction \
    --config "$SCREEN/03_stage3_epoch1_projection_control/run_config.yaml" \
    --checkpoint "$SCREEN/03_stage3_epoch1_projection_control/latest.pt" --annotations "$VAL" \
    --output "$SCREEN/03_stage3_epoch1_projection_control/validation_correction_100.json" \
    --shard-index 0 --num-shards 1 --max-samples 100 \
    --timesteps 300 100 20 > /dev/null 2>&1 &
AUDIT0=$!
CUDA_VISIBLE_DEVICES="${GPU_IDS[1]}" PYTHONNOUSERSITE=1 OMP_NUM_THREADS=4 \
  python -m src.audit_fragment_correction \
    --config "$SCREEN/03_stage3_epoch1_projection_rank/run_config.yaml" \
    --checkpoint "$SCREEN/03_stage3_epoch1_projection_rank/latest.pt" --annotations "$VAL" \
    --output "$SCREEN/03_stage3_epoch1_projection_rank/validation_correction_100.json" \
    --shard-index 0 --num-shards 1 --max-samples 100 \
    --timesteps 300 100 20 > /dev/null 2>&1 &
AUDIT1=$!
wait "$AUDIT0"
wait "$AUDIT1"
write_status "completed_stage3_validation_audits"
fi

write_status "screen_complete_review_metrics_before_full_training"
