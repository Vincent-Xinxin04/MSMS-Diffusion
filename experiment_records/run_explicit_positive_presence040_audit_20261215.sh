#!/usr/bin/env bash
set -Eeuo pipefail

ROOT=/hpc2hdd/home/fye374/LDX/MSMS-Diffusion
STAGE3="$ROOT/checkpoints/decoders/fragment_pipeline_20261214_stage2_stage3_diag/03_projection_corrector"
ANN="$ROOT/data/Processed data/NIST20_third_subset/annotation_data/validation_annotation.jsonl.gz"
PREV="$ROOT/checkpoints/decoders/fragments/explicit_positive_t100_followup_20261215"
OUT="$ROOT/checkpoints/decoders/fragments/explicit_positive_presence040_audit_20261215"
cd "$ROOT"
source /opt/miniconda3/etc/profile.d/conda.sh
conda activate dexinliu_MSDiffusion
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
for path in "$STAGE3/run_config.yaml" "$STAGE3/latest.pt" "$ANN" \
            "$PREV/audit/control/shard0.json" "$PREV/audit/control/shard1.json"; do
  [[ -s "$path" ]] || { echo "Missing input: $path" >&2; exit 2; }
done
[[ ! -e "$OUT" ]] || { echo "Refusing to overwrite $OUT" >&2; exit 3; }
mapfile -t GPU_IDS < <(nvidia-smi --query-gpu=index --format=csv,noheader | sed 's/[[:space:]]//g')
[[ "${#GPU_IDS[@]}" -ge 2 ]] || { echo "Expected at least two GPUs" >&2; exit 4; }
for gpu in "${GPU_IDS[0]}" "${GPU_IDS[1]}"; do
  free=$(nvidia-smi --id="$gpu" --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ')
  [[ "$free" =~ ^[0-9]+$ && "$free" -ge 50000 ]] || { echo "GPU $gpu below memory threshold" >&2; exit 5; }
done
mkdir -p "$OUT"
printf 'status=running\ngpus=%s,%s\nsamples=100\ntimestep=100\nmin_presence=0.40\n' "${GPU_IDS[0]}" "${GPU_IDS[1]}" > "$OUT/manifest.txt"
sha256sum "$STAGE3/latest.pt" "$ANN" >> "$OUT/manifest.txt"

run_shard() {
  local shard="$1" gpu="$2"
  CUDA_VISIBLE_DEVICES="$gpu" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
    python -m src.audit_fragment_correction \
      --config "$STAGE3/run_config.yaml" --checkpoint "$STAGE3/latest.pt" \
      --annotations "$ANN" --output "$OUT/shard${shard}.json" \
      --shard-index "$shard" --num-shards 2 --max-samples 100 --timesteps 100 \
      --set model.signed_fragment_evidence_enabled=false \
            model.explicit_positive_fragment_guidance_enabled=true \
            model.explicit_positive_fragment_guidance_weight=2.0 \
            model.explicit_positive_fragment_guidance_min_t=0.15 \
            model.explicit_positive_fragment_guidance_max_t=0.25 \
            model.explicit_positive_fragment_guidance_min_presence=0.40 \
      > "$OUT/shard${shard}.log" 2>&1
  printf 'exit=0\nfinished=%s\n' "$(date -Is)" > "$OUT/shard${shard}.status.txt"
}
run_shard 0 "${GPU_IDS[0]}" & p0=$!
run_shard 1 "${GPU_IDS[1]}" & p1=$!
s0=0; s1=0; wait "$p0" || s0=$?; wait "$p1" || s1=$?
printf 'shard0_exit=%s\nshard1_exit=%s\n' "$s0" "$s1" >> "$OUT/manifest.txt"
[[ $s0 -eq 0 && $s1 -eq 0 ]] || { echo 'status=failed' >> "$OUT/manifest.txt"; exit 6; }

python - "$OUT" "$PREV" <<'PY'
import json,pathlib,sys
import numpy as np
out,prev=map(pathlib.Path,sys.argv[1:])
new=[]
for shard in (0,1): new += json.loads((out/f'shard{shard}.json').read_text())['per_spectrum']
old=[]
for shard in (0,1): old += json.loads((prev/'audit'/'control'/f'shard{shard}.json').read_text())['per_spectrum']
def index(rows):
 d={int(r['input_index']):r for r in rows if int(r['timestep'])==100}
 if set(d)!=set(range(100)): raise SystemExit(f'coverage mismatch: {len(d)}')
 return d
c,t=index(old),index(new)
net=np.array([(t[i]['fixed']-t[i]['harmed'])-(c[i]['fixed']-c[i]['harmed']) for i in range(100)])
nll=np.array([t[i]['guided_nll_mean']-c[i]['guided_nll_mean'] for i in range(100)])
def ci(x,seed):
 rng=np.random.default_rng(seed); z=np.empty(20000)
 for start in range(0,20000,500):
  n=min(500,20000-start); z[start:start+n]=x[rng.integers(0,len(x),(n,len(x)))].mean(1)
 return [float(np.quantile(z,.025)),float(np.quantile(z,.975))]
summary={'samples':100,'timestep':100,'min_presence':.4,
 'control_fixed':sum(r['fixed'] for r in c.values()),'control_harmed':sum(r['harmed'] for r in c.values()),
 'treatment_fixed':sum(r['fixed'] for r in t.values()),'treatment_harmed':sum(r['harmed'] for r in t.values()),
 'paired_net_delta_mean':float(net.mean()),'paired_net_delta_95ci':ci(net,42),
 'paired_guided_nll_delta_mean':float(nll.mean()),'paired_guided_nll_delta_95ci':ci(nll,1042)}
summary['audit_gate_pass']=summary['paired_net_delta_95ci'][0]>0 and summary['paired_guided_nll_delta_95ci'][1]<=0
(out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps(summary,indent=2))
PY
GATE=$(python -c 'import json,sys; print(str(json.load(open(sys.argv[1]))["audit_gate_pass"]).lower())' "$OUT/summary.json")
printf 'audit_gate_pass=%s\nstatus=complete\nfinished=%s\n' "$GATE" "$(date -Is)" >> "$OUT/manifest.txt"
