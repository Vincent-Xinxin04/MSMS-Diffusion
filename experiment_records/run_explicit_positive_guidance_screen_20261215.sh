#!/usr/bin/env bash
set -euo pipefail

ROOT=/hpc2hdd/home/fye374/LDX/MSMS-Diffusion
BASE="$ROOT/checkpoints/decoders/base36"
STAGE3="$ROOT/checkpoints/decoders/fragment_pipeline_20261214_stage2_stage3_diag/03_projection_corrector"
DATA="$ROOT/data/Processed data/NIST20_third_subset"
INPUTS="$DATA/raw_data/validation_inputs.jsonl.gz"
REFS="$DATA/annotation_data/validation_references.json.gz"
OUT="$ROOT/checkpoints/decoders/fragments/explicit_positive_guidance_screen_20261215"

cd "$ROOT"
source /opt/miniconda3/etc/profile.d/conda.sh
conda activate dexinliu_MSDiffusion
for path in "$BASE/run_config.yaml" "$BASE/checkpoint_epoch36.pt" \
            "$STAGE3/run_config.yaml" "$STAGE3/latest.pt" "$INPUTS" "$REFS"; do
  [[ -s "$path" ]] || { echo "Missing input: $path" >&2; exit 2; }
done
[[ ! -e "$OUT" ]] || { echo "Refusing to overwrite $OUT" >&2; exit 3; }
mapfile -t GPU_IDS < <(nvidia-smi --query-gpu=index --format=csv,noheader | sed 's/[[:space:]]//g')
[[ "${#GPU_IDS[@]}" -ge 1 ]] || { echo "No GPU found" >&2; exit 4; }
GPU="${GPU_IDS[0]}"
GPU_FREE_MB=$(nvidia-smi --id="$GPU" --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ')
[[ "$GPU_FREE_MB" =~ ^[0-9]+$ && "$GPU_FREE_MB" -ge 50000 ]] || {
  echo "GPU $GPU has only ${GPU_FREE_MB:-unknown} MiB free. Refusing to compete with active inference." >&2
  exit 5
}
mkdir -p "$OUT"
printf 'status=running\ngpu=%s\ngpu_free_at_start_mib=%s\nspectra=100\ncandidates_per_spectrum=20\nfinal_step_attempts=32\nseed=42\ncommon_random_numbers=true\nreranker=disabled\ntest_split=unused\n' \
  "$GPU" "$GPU_FREE_MB" > "$OUT/manifest.txt"
sha256sum "$BASE/checkpoint_epoch36.pt" "$STAGE3/latest.pt" "$INPUTS" "$REFS" >> "$OUT/manifest.txt"
python - "$BASE/checkpoint_epoch36.pt" "$STAGE3/latest.pt" <<'PY' >> "$OUT/manifest.txt"
import torch, sys
base = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
stage3 = torch.load(sys.argv[2], map_location="cpu", weights_only=False)
for prefix in ("backbone.", "global_spectrum_encoder."):
    keys = {k for k in base["model"] if k.startswith(prefix)}
    other = {k for k in stage3["model"] if k.startswith(prefix)}
    if keys != other or any(not torch.equal(base["model"][k], stage3["model"][k]) for k in keys):
        raise SystemExit(f"Base36/Stage3 mismatch: {prefix}")
if not torch.equal(base["model"]["marginals"], stage3["model"]["marginals"]):
    raise SystemExit("Base36/Stage3 edge marginals differ")
if int(stage3.get("epoch", -1)) != 24:
    raise SystemExit(f"Expected full Stage3 epoch24, got {stage3.get('epoch')}")
print(f"stage3_epoch={stage3['epoch']}")
print(f"stage3_global_step={stage3.get('global_step')}")
PY

run_arm() {
  local arm="$1" config="$2" checkpoint="$3" enabled="$4" weight="$5"
  local arm_out="$OUT/$arm"
  mkdir "$arm_out"
  printf '%s\tweight=%s\tenabled=%s\n' "$arm" "$weight" "$enabled" >> "$OUT/arms.tsv"
  set +e
  CUDA_VISIBLE_DEVICES="$GPU" PYTHONNOUSERSITE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
    python -m src.sample \
      --config "$config" --checkpoint "$checkpoint" \
      --samples "$INPUTS" --reference-file "$REFS" \
      --output "$arm_out/predictions.json" --device cuda:0 --max-samples 100 \
      --samples-per-input 20 --final-step-attempts 32 --seed 42 \
      --require-connected --bond-presence-logit-bias 0 \
      --common-random-numbers --inference-mode --skip-mces --metric-workers 2 \
      --trace-steps 300 100 20 --no-progress \
      --set model.signed_fragment_evidence_enabled=false \
            model.explicit_positive_fragment_guidance_enabled="$enabled" \
            model.explicit_positive_fragment_guidance_weight="$weight"
  local status=$?
  set -e
  printf 'exit=%s\nfinished=%s\n' "$status" "$(date -Is)" > "$arm_out/status.txt"
  [[ "$status" -eq 0 ]] || return "$status"
}

set +e
run_arm base36 "$BASE/run_config.yaml" "$BASE/checkpoint_epoch36.pt" false 0
s0=$?
run_arm stage3_control "$STAGE3/run_config.yaml" "$STAGE3/latest.pt" false 0
s1=$?
run_arm positive_w050 "$STAGE3/run_config.yaml" "$STAGE3/latest.pt" true 0.5
s2=$?
run_arm positive_w100 "$STAGE3/run_config.yaml" "$STAGE3/latest.pt" true 1.0
s3=$?
run_arm positive_w200 "$STAGE3/run_config.yaml" "$STAGE3/latest.pt" true 2.0
s4=$?
set -e
printf 'base36_exit=%s\nstage3_control_exit=%s\npositive_w050_exit=%s\npositive_w100_exit=%s\npositive_w200_exit=%s\n' \
  "$s0" "$s1" "$s2" "$s3" "$s4" >> "$OUT/manifest.txt"
if [[ "$s0$s1$s2$s3$s4" != 00000 ]]; then
  printf 'status=arm_failed\nfinished=%s\n' "$(date -Is)" >> "$OUT/manifest.txt"
  exit 6
fi

python - "$OUT" <<'PY'
import json, pathlib, sys
from collections import defaultdict
from rdkit import Chem

out = pathlib.Path(sys.argv[1])
names = ("base36", "stage3_control", "positive_w050", "positive_w100", "positive_w200")
arms = {name: json.loads((out / name / "predictions.json").read_text()) for name in names}

def key(smiles):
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
    grouped, references = defaultdict(list), {}
    for row in result["results"]:
        idx = int(row["input_index"])
        grouped[idx].append(row)
        references[idx] = row.get("reference")
    per_arm[name] = {}
    for idx, rows in grouped.items():
        rows.sort(key=lambda row: int(row["candidate_index"]))
        ref_key = key(references[idx])
        pool = [key(row.get("smiles")) for row in rows]
        hit_ranks = [rank + 1 for rank, value in enumerate(pool) if ref_key and value == ref_key]
        per_arm[name][idx] = {
            "top1": bool(hit_ranks and hit_ranks[0] <= 1),
            "top5": bool(hit_ranks and hit_ranks[0] <= 5),
            "top10": bool(hit_ranks and hit_ranks[0] <= 10),
            "pool": bool(hit_ranks),
            "first_exact_rank": min(hit_ranks) if hit_ranks else None,
        }

common = sorted(set.intersection(*(set(per_arm[name]) for name in names)))
paired = {}
for name in names[1:]:
    paired[name] = {}
    for metric in ("top1", "top5", "top10", "pool"):
        lost = [i for i in common if per_arm["base36"][i][metric] and not per_arm[name][i][metric]]
        gained = [i for i in common if not per_arm["base36"][i][metric] and per_arm[name][i][metric]]
        paired[name][metric] = {
            "base36_hits": sum(per_arm["base36"][i][metric] for i in common),
            "arm_hits": sum(per_arm[name][i][metric] for i in common),
            "gained_indices": gained,
            "lost_indices": lost,
        }

summary = {
    "protocol": "Paired 100-spectrum validation screen, 20 candidates, seed42/common random numbers, 32 final-step attempts, connected filtering, no reranker, no test split, MCES skipped.",
    "spectra": len(common),
    "candidates_per_spectrum": 20,
    "metrics": {name: arms[name]["metrics"] for name in names},
    "paired_exact_hits": paired,
    "per_input": {name: {str(i): per_arm[name][i] for i in common} for name in names},
}
(out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

# Trace diagnostics isolate whether explicit evidence acts where expected and
# whether it raises graph validity/valence/connectivity failure rates.
trace_summary = {}
for name in names:
    chain_path = out / name / "predictions.json.chain_summary.json"
    data = json.loads(chain_path.read_text()) if chain_path.exists() else {}
    steps = data.get("steps", {})
    trace_summary[name] = {str(timestep): {
        key: step.get(key) for key in (
            "mean_abs_explicit_positive_fragment_correction",
            "mean_abs_bond_probability_change", "bond_argmax_changed_fraction",
            "before_overvalent_atoms", "after_overvalent_atoms",
            "before_components", "after_components",
        ) if key in step
    } for timestep, step in steps.items()}
summary["trace_summary"] = trace_summary
(out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
PY

sha256sum "$OUT"/*/predictions.json "$OUT"/*/predictions.json.chain_summary.json "$OUT/summary.json" >> "$OUT/manifest.txt"
printf 'status=complete\nfinished=%s\n' "$(date -Is)" >> "$OUT/manifest.txt"
