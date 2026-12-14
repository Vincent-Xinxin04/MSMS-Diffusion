#!/usr/bin/env bash
set -euo pipefail

ROOT=/hpc2hdd/home/fye374/LDX/MSMS-Diffusion
BASE="$ROOT/checkpoints/decoders/base36"
PARENT="$ROOT/checkpoints/decoders/fragment_pipeline_20261214_stage2_stage3_diag/03_projection_corrector"
DATA="$ROOT/data/Processed data/NIST20_third_subset"
INPUTS="$DATA/raw_data/validation_inputs.jsonl.gz"
REFS="$DATA/annotation_data/validation_references.json.gz"
TRAIN_DATA="$DATA/annotation_data/train_annotation.jsonl.gz"
TRAIN_REFS="$DATA/annotation_data/train_references.json.gz"
OUT="$ROOT/checkpoints/decoders/fragments/signed"
TRAIN_OUT="$OUT/train"
EVAL_OUT="$OUT/eval100"

cd "$ROOT"
source /opt/miniconda3/etc/profile.d/conda.sh
conda activate dexinliu_MSDiffusion
for path in "$BASE/run_config.yaml" "$BASE/checkpoint_epoch36.pt" \
            "$PARENT/run_config.yaml" "$PARENT/latest.pt" \
            "$TRAIN_DATA" "$TRAIN_REFS" "$INPUTS" "$REFS"; do
  [[ -s "$path" ]] || { echo "Missing input: $path" >&2; exit 2; }
done
[[ ! -e "$OUT" ]] || { echo "Refusing to overwrite $OUT" >&2; exit 3; }
mapfile -t GPU_IDS < <(nvidia-smi --query-gpu=index --format=csv,noheader | sed 's/[[:space:]]//g')
[[ "${#GPU_IDS[@]}" -eq 2 ]] || { echo "Expected two GPUs, found ${#GPU_IDS[@]}" >&2; exit 4; }
GPU_CSV=$(IFS=,; printf '%s' "${GPU_IDS[*]}")
mkdir -p "$TRAIN_OUT" "$EVAL_OUT"
printf 'status=training\ngpus=%s\nsource_epoch=24\ntarget_epoch=27\nadded_epochs=3\nseed=42\nmode=positive_and_no_bond_evidence\n' \
  "${GPU_IDS[*]}" > "$OUT/manifest.txt"
sha256sum "$BASE/checkpoint_epoch36.pt" "$PARENT/latest.pt" "$TRAIN_DATA" "$TRAIN_REFS" "$INPUTS" "$REFS" \
  >> "$OUT/manifest.txt"
python - "$BASE/checkpoint_epoch36.pt" "$PARENT/latest.pt" <<'PY'
import sys, torch
base = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
stage3 = torch.load(sys.argv[2], map_location="cpu", weights_only=False)
for prefix in ("backbone.", "global_spectrum_encoder."):
    keys = {k for k in base["model"] if k.startswith(prefix)}
    other = {k for k in stage3["model"] if k.startswith(prefix)}
    if keys != other or any(not torch.equal(base["model"][k], stage3["model"][k]) for k in keys):
        raise SystemExit(f"Base36/Stage3 mismatch: {prefix}")
if int(stage3.get("epoch", -1)) != 24:
    raise SystemExit(f"Expected parent Stage-3 epoch 24, got {stage3.get('epoch')}")
PY

TRAIN_CMD=(python -m torch.distributed.run --standalone --nproc_per_node=2 -m src.train
  --config "$PARENT/run_config.yaml"
  --train-annotations "$TRAIN_DATA" --train-references "$TRAIN_REFS"
  --skip-validation --seed 42 --epochs 27 --batch-size 32
  --loader-workers 4 --prior-workers 8 --checkpoint-every-steps 1000
  --diagnostic-batches 8 --run-dir "$TRAIN_OUT"
  --ablation cascade_supervised --training-stage projection_corrector
  --initialize-from-checkpoint "$PARENT/latest.pt"
  --set model.signed_fragment_evidence_enabled=true)
{ printf 'train_command='; printf '%q ' "${TRAIN_CMD[@]}"; printf '\n'; } >> "$OUT/manifest.txt"
set +e
CUDA_VISIBLE_DEVICES="$GPU_CSV" PYTHONNOUSERSITE=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 \
  "${TRAIN_CMD[@]}" >/dev/null 2>&1
train_status=$?
set -e
printf 'training_exit=%s\ntraining_finished=%s\n' "$train_status" "$(date -Is)" >> "$OUT/manifest.txt"
if [[ "$train_status" -ne 0 ]]; then
  printf 'status=training_failed\n' >> "$OUT/manifest.txt"
  exit 5
fi
CHECKPOINT="$TRAIN_OUT/latest.pt"
[[ -s "$CHECKPOINT" && -s "$TRAIN_OUT/run_config.yaml" ]] || {
  printf 'status=training_artifact_missing\n' >> "$OUT/manifest.txt"; exit 6;
}
sha256sum "$CHECKPOINT" "$TRAIN_OUT/run_config.yaml" >> "$OUT/manifest.txt"
printf 'status=evaluating\n' >> "$OUT/manifest.txt"

run_arm() {
  local arm="$1" gpu="$2" config="$3" checkpoint="$4"
  (
    set +e
    CUDA_VISIBLE_DEVICES="$gpu" PYTHONNOUSERSITE=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 \
      python -m src.sample --config "$config" --checkpoint "$checkpoint" \
        --samples "$INPUTS" --reference-file "$REFS" --output "$EVAL_OUT/$arm.json" \
        --device cuda:0 --max-samples 100 --samples-per-input 20 \
        --final-step-attempts 32 --seed 42 --require-connected \
        --bond-presence-logit-bias 0 --common-random-numbers --inference-mode \
        --skip-mces --metric-workers 4 --no-progress
    status=$?
    printf 'exit=%s\nfinished=%s\n' "$status" "$(date -Is)" > "$EVAL_OUT/$arm.status.txt"
    exit "$status"
  ) </dev/null >/dev/null 2>&1 &
  printf '%s_pid=%s\n' "$arm" "$!" >> "$OUT/manifest.txt"
}
run_arm base36 "${GPU_IDS[0]}" "$BASE/run_config.yaml" "$BASE/checkpoint_epoch36.pt"
pid0=$!
run_arm signed_stage3 "${GPU_IDS[1]}" "$TRAIN_OUT/run_config.yaml" "$CHECKPOINT"
pid1=$!
status0=0; status1=0
wait "$pid0" || status0=$?
wait "$pid1" || status1=$?
if [[ "$status0" -ne 0 || "$status1" -ne 0 ]]; then
  printf 'status=evaluation_failed\nbase36_exit=%s\nsigned_stage3_exit=%s\n' "$status0" "$status1" >> "$OUT/manifest.txt"
  exit 7
fi

python - "$EVAL_OUT" <<'PY'
import json, pathlib, sys
from collections import defaultdict
from rdkit import Chem
out = pathlib.Path(sys.argv[1])
arms = {name: json.loads((out / f"{name}.json").read_text()) for name in ("base36", "signed_stage3")}
def inchikey(smiles):
    if not smiles:
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    try:
        return Chem.MolToInchiKey(mol)
    except Exception:
        return None
per_arm = {}
for name, result in arms.items():
    groups, refs = defaultdict(list), {}
    for row in result["results"]:
        idx = int(row["input_index"]); groups[idx].append(row); refs[idx] = row.get("reference")
    per_arm[name] = {}
    for idx, rows in groups.items():
        rows.sort(key=lambda row: int(row["candidate_index"]))
        key = inchikey(refs[idx])
        per_arm[name][idx] = {k: bool(key and any(inchikey(r.get("smiles")) == key for r in rows[:k])) for k in (1, 5, 10)}
common = sorted(set(per_arm["base36"]) & set(per_arm["signed_stage3"]))
paired = {}
for k in (1, 5, 10):
    base_only = [i for i in common if per_arm["base36"][i][k] and not per_arm["signed_stage3"][i][k]]
    signed_only = [i for i in common if not per_arm["base36"][i][k] and per_arm["signed_stage3"][i][k]]
    paired[str(k)] = {"base36_hits": sum(per_arm["base36"][i][k] for i in common),
                      "signed_stage3_hits": sum(per_arm["signed_stage3"][i][k] for i in common),
                      "both": sum(per_arm["base36"][i][k] and per_arm["signed_stage3"][i][k] for i in common),
                      "base36_only_indices": base_only, "signed_stage3_only_indices": signed_only}
summary = {"protocol": "Paired first-100 validation screen; 20 candidates; signed positive/no-bond fragment evidence trained on train split; MCES skipped.",
           "spectra": len(common), "candidates_per_spectrum": 20,
           "metrics": {name: result["metrics"] for name, result in arms.items()},
           "paired_exact_hits": paired}
(out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
PY
sha256sum "$EVAL_OUT/base36.json" "$EVAL_OUT/signed_stage3.json" "$EVAL_OUT/summary.json" >> "$OUT/manifest.txt"
printf 'status=complete\nfinished=%s\n' "$(date -Is)" >> "$OUT/manifest.txt"
