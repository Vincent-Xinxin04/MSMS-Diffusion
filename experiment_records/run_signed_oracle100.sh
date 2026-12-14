#!/usr/bin/env bash
set -euo pipefail

ROOT=/hpc2hdd/home/fye374/LDX/MSMS-Diffusion
STAGE3="$ROOT/checkpoints/decoders/fragment_pipeline_20261214_stage2_stage3_diag/03_projection_corrector"
DATA="$ROOT/data/Processed data/NIST20_third_subset"
INPUTS="$DATA/raw_data/validation_inputs.jsonl.gz"
REFS="$DATA/annotation_data/validation_references.json.gz"
ANN="$DATA/annotation_data/validation_annotation.jsonl.gz"
OUT="$ROOT/checkpoints/decoders/fragments/signed/oracle100"

cd "$ROOT"
source /opt/miniconda3/etc/profile.d/conda.sh
conda activate dexinliu_MSDiffusion
for path in "$STAGE3/run_config.yaml" "$STAGE3/latest.pt" "$INPUTS" "$REFS" "$ANN"; do
  [[ -s "$path" ]] || { echo "Missing input: $path" >&2; exit 2; }
done
[[ ! -e "$OUT" ]] || { echo "Refusing to overwrite $OUT" >&2; exit 3; }
mapfile -t GPU_IDS < <(nvidia-smi --query-gpu=index --format=csv,noheader | sed 's/[[:space:]]//g')
[[ "${#GPU_IDS[@]}" -eq 2 ]] || { echo "Expected two GPUs, found ${#GPU_IDS[@]}" >&2; exit 4; }
GPU_CSV=$(IFS=,; printf '%s' "${GPU_IDS[*]}")
mkdir -p "$OUT"
printf 'status=running\ngpus=%s\nspectra=100\ncandidates_per_spectrum=20\nfinal_step_attempts=32\nseed=42\ncheckpoint=full_stage3_epoch24\ncomparison=oracle_positive_vs_oracle_signed\n' \
  "${GPU_IDS[*]}" > "$OUT/manifest.txt"
python - "$STAGE3/latest.pt" <<'PY'
import sys, torch
c = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
if int(c.get("epoch", -1)) != 24:
    raise SystemExit(f"Expected Stage-3 epoch24, got {c.get('epoch')}")
print(f"checkpoint_epoch={c['epoch']} global_step={c.get('global_step')}")
PY
sha256sum "$STAGE3/latest.pt" "$INPUTS" "$REFS" "$ANN" >> "$OUT/manifest.txt"

run_arm() {
  local arm="$1" gpu="$2" signed="$3"
  (
    set +e
    CUDA_VISIBLE_DEVICES="$gpu" PYTHONNOUSERSITE=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 \
      python -m src.sample --config "$STAGE3/run_config.yaml" --checkpoint "$STAGE3/latest.pt" \
        --samples "$INPUTS" --reference-file "$REFS" --fragment-oracle-annotations "$ANN" \
        --output "$OUT/$arm.json" --device cuda:0 --max-samples 100 --samples-per-input 20 \
        --final-step-attempts 32 --seed 42 --require-connected --bond-presence-logit-bias 0 \
        --common-random-numbers --inference-mode --skip-mces --metric-workers 4 --no-progress \
        --set "model.signed_fragment_evidence_enabled=$signed"
    status=$?
    printf 'exit=%s\nfinished=%s\n' "$status" "$(date -Is)" > "$OUT/$arm.status.txt"
    exit "$status"
  ) </dev/null >/dev/null 2>&1 &
  printf '%s_pid=%s\n' "$arm" "$!" >> "$OUT/manifest.txt"
}

run_arm oracle_positive "${GPU_IDS[0]}" false
pid0=$!
run_arm oracle_signed "${GPU_IDS[1]}" true
pid1=$!
status0=0; status1=0
wait "$pid0" || status0=$?
wait "$pid1" || status1=$?
if [[ "$status0" -ne 0 || "$status1" -ne 0 ]]; then
  printf 'status=evaluation_failed\npositive_exit=%s\nsigned_exit=%s\n' "$status0" "$status1" >> "$OUT/manifest.txt"
  exit 5
fi

python - "$OUT" <<'PY'
import json, pathlib, sys
from collections import defaultdict
from rdkit import Chem

out = pathlib.Path(sys.argv[1])
arms = {name: json.loads((out / f"{name}.json").read_text())
        for name in ("oracle_positive", "oracle_signed")}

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
    groups, references = defaultdict(list), {}
    for row in result["results"]:
        index = int(row["input_index"])
        groups[index].append(row)
        references[index] = row.get("reference")
    per_arm[name] = {}
    for index, rows in groups.items():
        rows.sort(key=lambda row: int(row["candidate_index"]))
        ref = inchikey(references[index])
        per_arm[name][index] = {
            k: bool(ref and any(inchikey(row.get("smiles")) == ref for row in rows[:k]))
            for k in (1, 5, 10, 20)
        }

common = sorted(set(per_arm["oracle_positive"]) & set(per_arm["oracle_signed"]))
paired = {}
for k in (1, 5, 10, 20):
    positive_only = [i for i in common if per_arm["oracle_positive"][i][k] and not per_arm["oracle_signed"][i][k]]
    signed_only = [i for i in common if not per_arm["oracle_positive"][i][k] and per_arm["oracle_signed"][i][k]]
    paired[str(k)] = {
        "positive_hits": sum(per_arm["oracle_positive"][i][k] for i in common),
        "signed_hits": sum(per_arm["oracle_signed"][i][k] for i in common),
        "both": sum(per_arm["oracle_positive"][i][k] and per_arm["oracle_signed"][i][k] for i in common),
        "positive_only_indices": positive_only,
        "signed_only_indices": signed_only,
    }

summary = {
    "protocol": "Paired first-100 validation oracle screen; exact InChIKey; same epoch24 Stage-3 weights; only inclusion of annotated no-bond evidence differs; MCES skipped.",
    "spectra": len(common),
    "candidates_per_spectrum": 20,
    "metrics": {name: result["metrics"] for name, result in arms.items()},
    "paired_exact_hits": paired,
}
(out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
PY
sha256sum "$OUT/oracle_positive.json" "$OUT/oracle_signed.json" "$OUT/summary.json" >> "$OUT/manifest.txt"
printf 'status=complete\nfinished=%s\n' "$(date -Is)" >> "$OUT/manifest.txt"
