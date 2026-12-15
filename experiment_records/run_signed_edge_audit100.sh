#!/usr/bin/env bash
set -euo pipefail

ROOT=/hpc2hdd/home/fye374/LDX/MSMS-Diffusion
STAGE3="$ROOT/checkpoints/decoders/fragment_pipeline_20261214_stage2_stage3_diag/03_projection_corrector"
ANN="$ROOT/data/Processed data/NIST20_third_subset/annotation_data/validation_annotation.jsonl.gz"
OUT="$ROOT/checkpoints/decoders/fragments/signed/edge100"

cd "$ROOT"
source /opt/miniconda3/etc/profile.d/conda.sh
conda activate dexinliu_MSDiffusion
for path in "$STAGE3/run_config.yaml" "$STAGE3/latest.pt" "$ANN"; do
  [[ -s "$path" ]] || { echo "Missing input: $path" >&2; exit 2; }
done
[[ ! -e "$OUT" ]] || { echo "Refusing to overwrite $OUT" >&2; exit 3; }
mapfile -t GPU_IDS < <(nvidia-smi --query-gpu=index --format=csv,noheader | sed 's/[[:space:]]//g')
[[ "${#GPU_IDS[@]}" -eq 2 ]] || { echo "Expected two GPUs, found ${#GPU_IDS[@]}" >&2; exit 4; }
mkdir -p "$OUT"
printf 'status=running\ngpus=%s\nsamples=100\ntimesteps=300,100,20\nseed=42\ncheckpoint=full_stage3_epoch24\ncomparison=teacher_forced_oracle_positive_vs_signed\n' \
  "${GPU_IDS[*]}" > "$OUT/manifest.txt"
sha256sum "$STAGE3/latest.pt" "$ANN" >> "$OUT/manifest.txt"

run_arm() {
  local arm="$1" gpu="$2" signed="$3"
  (
    set +e
    CUDA_VISIBLE_DEVICES="$gpu" PYTHONNOUSERSITE=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 \
      python -m src.audit_fragment_correction \
        --config "$STAGE3/run_config.yaml" --checkpoint "$STAGE3/latest.pt" --annotations "$ANN" \
        --output "$OUT/$arm.json" --shard-index 0 --num-shards 1 --max-samples 100 \
        --timesteps 300 100 20 --oracle-evidence \
        --set "model.signed_fragment_evidence_enabled=$signed"
    status=$?
    printf 'exit=%s\nfinished=%s\n' "$status" "$(date -Is)" > "$OUT/$arm.status.txt"
    exit "$status"
  ) </dev/null >/dev/null 2>&1 &
  printf '%s_pid=%s\n' "$arm" "$!" >> "$OUT/manifest.txt"
}

run_arm positive "${GPU_IDS[0]}" false
pid0=$!
run_arm signed "${GPU_IDS[1]}" true
pid1=$!
status0=0; status1=0
wait "$pid0" || status0=$?
wait "$pid1" || status1=$?
if [[ "$status0" -ne 0 || "$status1" -ne 0 ]]; then
  printf 'status=audit_failed\npositive_exit=%s\nsigned_exit=%s\n' "$status0" "$status1" >> "$OUT/manifest.txt"
  exit 5
fi

python - "$OUT" <<'PY'
import json, pathlib, sys
out = pathlib.Path(sys.argv[1])
arms = {name: json.loads((out / f"{name}.json").read_text()) for name in ("positive", "signed")}
metrics = {}
for arm, payload in arms.items():
    metrics[arm] = {}
    for timestep, row in payload["timesteps"].items():
        derived = dict(row)
        for prefix in ("base", "guided"):
            tp = row.get(f"{prefix}_presence_tp", 0)
            fp = row.get(f"{prefix}_presence_fp", 0)
            fn = row.get(f"{prefix}_presence_fn", 0)
            precision = tp / max(1, tp + fp)
            recall = tp / max(1, tp + fn)
            derived[f"{prefix}_presence_precision"] = precision
            derived[f"{prefix}_presence_recall"] = recall
            derived[f"{prefix}_presence_f1"] = 2 * precision * recall / max(1e-12, precision + recall)
            correct = row.get(f"{prefix}_bond_type_correct", 0)
            true_bonds = row.get("true_bond_count", 0)
            predicted_bonds = row.get(f"{prefix}_true_bond_predicted_bond", 0)
            derived[f"{prefix}_bond_type_accuracy_on_true_bonds"] = correct / max(1, true_bonds)
            conditional_correct = row.get(f"{prefix}_bond_type_correct_when_predicted_bond", 0)
            derived[f"{prefix}_bond_type_accuracy_given_bond_prediction"] = conditional_correct / max(1, predicted_bonds)
            confusion = [
                [row.get(f"{prefix}_confusion_{truth}_{prediction}", 0) for prediction in range(5)]
                for truth in range(5)
            ]
            derived[f"{prefix}_five_class_confusion_matrix"] = confusion
            derived[f"{prefix}_five_class_precision_recall"] = {
                str(class_id): {
                    "precision": confusion[class_id][class_id] / max(
                        1, sum(confusion[truth_id][class_id] for truth_id in range(5))
                    ),
                    "recall": confusion[class_id][class_id] / max(1, sum(confusion[class_id])),
                }
                for class_id in range(5)
            }
        metrics[arm][timestep] = derived

summary = {
    "protocol": "Paired teacher-forced audit on first 100 validation annotations; same epoch24 Stage-3 weights and noisy parent graphs; positive-only vs positive+no-bond gold evidence; exact presence and bond-type correction measured separately.",
    "samples": 100,
    "timesteps": sorted(arms["positive"]["timesteps"], key=int, reverse=True),
    "metrics": metrics,
}
(out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
PY
sha256sum "$OUT/positive.json" "$OUT/signed.json" "$OUT/summary.json" >> "$OUT/manifest.txt"
printf 'status=complete\nfinished=%s\n' "$(date -Is)" >> "$OUT/manifest.txt"
