#!/usr/bin/env bash
set -Eeuo pipefail

ROOT=/hpc2hdd/home/fye374/LDX/MSMS-Diffusion
BASE="$ROOT/checkpoints/decoders/base36"
STAGE3="$ROOT/checkpoints/decoders/fragment_pipeline_20261214_stage2_stage3_diag/03_projection_corrector"
DATA="$ROOT/data/Processed data/NIST20_third_subset"
ANN="$DATA/annotation_data/validation_annotation.jsonl.gz"
INPUTS="$DATA/raw_data/validation_inputs.jsonl.gz"
REFS="$DATA/annotation_data/validation_references.json.gz"
OUT="$ROOT/checkpoints/decoders/fragments/explicit_positive_t100_followup_20261215"

cd "$ROOT"
source /opt/miniconda3/etc/profile.d/conda.sh
conda activate dexinliu_MSDiffusion
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2

for path in "$BASE/run_config.yaml" "$BASE/checkpoint_epoch36.pt" \
            "$STAGE3/run_config.yaml" "$STAGE3/latest.pt" "$ANN" "$INPUTS" "$REFS"; do
  [[ -s "$path" ]] || { echo "Missing input: $path" >&2; exit 2; }
done
[[ ! -e "$OUT" ]] || { echo "Refusing to overwrite $OUT" >&2; exit 3; }
mapfile -t GPU_IDS < <(nvidia-smi --query-gpu=index --format=csv,noheader | sed 's/[[:space:]]//g')
[[ "${#GPU_IDS[@]}" -ge 2 ]] || { echo "Expected at least two GPUs" >&2; exit 4; }
GPU0="${GPU_IDS[0]}"; GPU1="${GPU_IDS[1]}"
for gpu in "$GPU0" "$GPU1"; do
  free=$(nvidia-smi --id="$gpu" --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ')
  [[ "$free" =~ ^[0-9]+$ && "$free" -ge 50000 ]] || {
    echo "GPU $gpu has ${free:-unknown} MiB free, below 50000 MiB" >&2; exit 5;
  }
done
mkdir -p "$OUT"
printf 'status=running\ngpus=%s,%s\ncreated=%s\n' "$GPU0" "$GPU1" "$(date -Is)" > "$OUT/manifest.txt"
sha256sum "$BASE/checkpoint_epoch36.pt" "$STAGE3/latest.pt" "$ANN" "$INPUTS" "$REFS" >> "$OUT/manifest.txt"

# Verify the intended epoch-24 checkpoint before spending GPU time.
python - "$STAGE3/latest.pt" <<'PY' >> "$OUT/manifest.txt"
import sys, torch
p=torch.load(sys.argv[1], map_location="cpu", weights_only=False)
if int(p.get("epoch", -1)) != 24:
    raise SystemExit(f"Expected full Stage-3 epoch24, got {p.get('epoch')}")
print(f"stage3_epoch={p['epoch']} global_step={p.get('global_step')}")
PY

audit_arm() {
  local arm="$1" shard="$2" gpu="$3" enabled="$4"
  local dir="$OUT/audit/$arm"
  mkdir -p "$dir"
  CUDA_VISIBLE_DEVICES="$gpu" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
    python -m src.audit_fragment_correction \
      --config "$STAGE3/run_config.yaml" --checkpoint "$STAGE3/latest.pt" \
      --annotations "$ANN" --output "$dir/shard${shard}.json" \
      --shard-index "$shard" --num-shards 2 --max-samples 100 \
      --timesteps 75 100 125 \
      --set model.signed_fragment_evidence_enabled=false \
            model.explicit_positive_fragment_guidance_enabled="$enabled" \
            model.explicit_positive_fragment_guidance_weight=2.0 \
            model.explicit_positive_fragment_guidance_min_t=0.15 \
            model.explicit_positive_fragment_guidance_max_t=0.25 \
      > "$dir/shard${shard}.log" 2>&1
  printf 'exit=0\nfinished=%s\n' "$(date -Is)" > "$dir/shard${shard}.status.txt"
}

run_pair() {
  local arm="$1" enabled="$2"
  local p0 p1 s0=0 s1=0
  audit_arm "$arm" 0 "$GPU0" "$enabled" & p0=$!
  audit_arm "$arm" 1 "$GPU1" "$enabled" & p1=$!
  wait "$p0" || s0=$?; wait "$p1" || s1=$?
  printf '%s_shard0_exit=%s\n%s_shard1_exit=%s\n' "$arm" "$s0" "$arm" "$s1" >> "$OUT/manifest.txt"
  [[ $s0 -eq 0 && $s1 -eq 0 ]]
}

run_pair control false || { echo 'status=audit_control_failed' >> "$OUT/manifest.txt"; exit 6; }
run_pair treatment true || { echo 'status=audit_treatment_failed' >> "$OUT/manifest.txt"; exit 7; }

python - "$OUT" <<'PY'
import json, pathlib, sys
import numpy as np
out=pathlib.Path(sys.argv[1]); arms={}
for arm in ('control','treatment'):
    rows=[]
    for shard in (0,1):
        p=json.loads((out/'audit'/arm/f'shard{shard}.json').read_text())
        rows.extend(p['per_spectrum'])
    arms[arm]=rows
    by_step={}
    for step in (75,100,125):
        selected=[r for r in rows if int(r['timestep'])==step]
        ids=[int(r['input_index']) for r in selected]
        if len(ids)!=100 or len(set(ids))!=100 or set(ids)!=set(range(100)):
            raise SystemExit(f'{arm} t={step} coverage error: n={len(ids)} unique={len(set(ids))}')
        by_step[str(step)]=selected
    arms[arm]=by_step

def boot_ci(values, seed=42, reps=20000):
    x=np.asarray(values,dtype=float)
    rng=np.random.default_rng(seed)
    means=np.empty(reps)
    for start in range(0,reps,500):
        n=min(500,reps-start)
        means[start:start+n]=x[rng.integers(0,len(x),size=(n,len(x)))].mean(axis=1)
    return [float(np.quantile(means,.025)),float(np.quantile(means,.975))]

stats={}; passes=True
for step in (75,100,125):
    c={int(r['input_index']):r for r in arms['control'][str(step)]}
    t={int(r['input_index']):r for r in arms['treatment'][str(step)]}
    ids=sorted(c)
    net=np.array([(t[i]['fixed']-t[i]['harmed'])-(c[i]['fixed']-c[i]['harmed']) for i in ids])
    nll=np.array([t[i]['guided_nll_mean']-c[i]['guided_nll_mean'] for i in ids])
    stats[str(step)]={
      'control_fixed':sum(r['fixed'] for r in c.values()),'control_harmed':sum(r['harmed'] for r in c.values()),
      'treatment_fixed':sum(r['fixed'] for r in t.values()),'treatment_harmed':sum(r['harmed'] for r in t.values()),
      'paired_net_fixed_minus_harmed_delta_mean':float(net.mean()),'paired_net_delta_95ci':boot_ci(net,seed=step),
      'paired_guided_nll_delta_mean':float(nll.mean()),'paired_guided_nll_delta_95ci':boot_ci(nll,seed=step+1000),
      'control_guided_nll_mean':float(np.mean([c[i]['guided_nll_mean'] for i in ids])),
      'treatment_guided_nll_mean':float(np.mean([t[i]['guided_nll_mean'] for i in ids])),
    }
gate=stats['100']['paired_net_delta_95ci'][0] > 0 and stats['100']['paired_guided_nll_delta_95ci'][1] <= 0

# Explicit per-edge input-68 evidence is retained for direct diagnosis.
input68={}
for arm in ('control','treatment'):
  input68[arm]={}
  for step in (75,100,125):
    matches=[r for r in arms[arm][str(step)] if int(r['input_index'])==68]
    input68[arm][str(step)]=matches[0]['changed_edges'] if matches else None

summary={'protocol':'Paired teacher-forced audit, same epoch24 checkpoint and fixed validation noise, first 100 spectra, 20,000 paired bootstrap resamples.',
 'samples':100,'timesteps':stats,'gate_t100_pass':bool(gate),
 'gate_definition':'paired net fixed-minus-harmed 95% CI lower bound > 0 and paired guided-NLL delta 95% CI upper bound <= 0',
 'input_index_68_changed_edges':input68}
(out/'audit_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps({'gate_t100_pass':gate,'t100':stats['100']},indent=2))
PY

GATE=$(python -c 'import json,sys; print(str(json.load(open(sys.argv[1]))["gate_t100_pass"]).lower())' "$OUT/audit_summary.json")
printf 'audit_gate_t100=%s\n' "$GATE" >> "$OUT/manifest.txt"
if [[ "$GATE" != true ]]; then
  printf 'status=stopped_at_audit_gate\nfinished=%s\n' "$(date -Is)" >> "$OUT/manifest.txt"
  exit 0
fi

# Gate passed. Use the same 2-way sharding for every generation arm so all
# three arms receive identical spectrum-level random streams.
sample_arm() {
  local arm="$1" shard="$2" gpu="$3" config="$4" ckpt="$5" enabled="$6"
  local dir="$OUT/generation/$arm"; mkdir -p "$dir"
  CUDA_VISIBLE_DEVICES="$gpu" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
    python -m src.sample --config "$config" --checkpoint "$ckpt" \
      --samples "$INPUTS" --reference-file "$REFS" \
      --output "$dir/shard${shard}.json" --device cuda:0 \
      --max-samples 100 --samples-per-input 20 --final-step-attempts 32 --seed 42 \
      --require-connected --bond-presence-logit-bias 0 --common-random-numbers \
      --inference-mode --skip-mces --metric-workers 2 --no-progress \
      --shard-index "$shard" --num-shards 2 \
      --set model.signed_fragment_evidence_enabled=false \
            model.explicit_positive_fragment_guidance_enabled="$enabled" \
            model.explicit_positive_fragment_guidance_weight=2.0 \
            model.explicit_positive_fragment_guidance_min_t=0.15 \
            model.explicit_positive_fragment_guidance_max_t=0.25 \
      > "$dir/shard${shard}.log" 2>&1
  printf 'exit=0\nfinished=%s\n' "$(date -Is)" > "$dir/shard${shard}.status.txt"
}
for arm in base36 stage3_control treatment; do
  if [[ "$arm" == base36 ]]; then config="$BASE/run_config.yaml"; ckpt="$BASE/checkpoint_epoch36.pt"; enabled=false
  elif [[ "$arm" == stage3_control ]]; then config="$STAGE3/run_config.yaml"; ckpt="$STAGE3/latest.pt"; enabled=false
  else config="$STAGE3/run_config.yaml"; ckpt="$STAGE3/latest.pt"; enabled=true; fi
  p0=0; p1=0; s0=0; s1=0
  sample_arm "$arm" 0 "$GPU0" "$config" "$ckpt" "$enabled" & p0=$!
  sample_arm "$arm" 1 "$GPU1" "$config" "$ckpt" "$enabled" & p1=$!
  wait "$p0" || s0=$?; wait "$p1" || s1=$?
  printf 'generation_%s_shard0_exit=%s\ngeneration_%s_shard1_exit=%s\n' "$arm" "$s0" "$arm" "$s1" >> "$OUT/manifest.txt"
  [[ $s0 -eq 0 && $s1 -eq 0 ]] || { printf 'status=generation_%s_failed\n' "$arm" >> "$OUT/manifest.txt"; exit 8; }
done

python - "$OUT" <<'PY'
import json,pathlib,sys
out=pathlib.Path(sys.argv[1]); summary={}
for arm in ('base36','stage3_control','treatment'):
  records=[]
  for shard in (0,1):
    p=json.loads((out/'generation'/arm/f'shard{shard}.json').read_text())
    # src.sample stores shard-local input_index after slicing the spectra.
    # Restore the original validation index before pairing the shards.
    for row in p['results']:
      row=dict(row)
      row['input_index']=2*int(row['input_index'])+shard
      records.append(row)
  grouped={}
  for r in records: grouped.setdefault(int(r['input_index']),[]).append(r)
  if set(grouped)!=set(range(100)) or any(len(v)!=20 for v in grouped.values()):
    raise SystemExit(f'{arm}: incomplete generation coverage')
  try:
    from rdkit import Chem
    def ik(s):
      m=Chem.MolFromSmiles(s) if s else None
      return Chem.MolToInchiKey(m) if m else None
  except Exception: ik=lambda s:s
  per={}
  for i,rows in grouped.items():
    rows.sort(key=lambda r:int(r['candidate_index']))
    ref=ik(rows[0].get('reference'))
    ranks=[int(r['candidate_index'])+1 for r in rows if ref and ik(r.get('smiles'))==ref]
    rank=min(ranks) if ranks else None
    per[i]={'first_exact_rank':rank,'top1':bool(rank and rank<=1),'top5':bool(rank and rank<=5),'top10':bool(rank and rank<=10),'pool':rank is not None}
  summary[arm]={'hits':{k:sum(x[k] for x in per.values()) for k in ('top1','top5','top10','pool')},'per_input':per}
base=summary['base36']['per_input']
for arm in ('stage3_control','treatment'):
  current=summary[arm]['per_input']; summary[arm]['paired_vs_base36']={}
  for k in ('top1','top5','top10','pool'):
    summary[arm]['paired_vs_base36'][k]={'gained':[i for i in range(100) if current[i][k] and not base[i][k]],'lost':[i for i in range(100) if base[i][k] and not current[i][k]]}
control=summary['stage3_control']['per_input']; treatment=summary['treatment']['per_input']
summary['treatment']['paired_vs_stage3']={}
for k in ('top5','top10'):
  gained=[i for i in range(100) if treatment[i][k] and not control[i][k]]
  lost=[i for i in range(100) if control[i][k] and not treatment[i][k]]
  summary['treatment']['paired_vs_stage3'][k]={'gained':gained,'lost':lost,'net_gain':len(gained)-len(lost)}
summary['generation_gate_pass']=not summary['treatment']['paired_vs_base36']['pool']['lost'] and any(summary['treatment']['paired_vs_stage3'][k]['net_gain']>0 for k in ('top5','top10'))
summary['gate_definition']='Treatment loses no Base36 pool exact hits and has a positive paired net gain in Top5 or Top10 over Stage3 control.'
(out/'generation_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps({'generation_gate_pass':summary['generation_gate_pass'],'hits':{a:summary[a]['hits'] for a in summary}},indent=2))
PY
printf 'status=generation_screen_complete\nfinished=%s\n' "$(date -Is)" >> "$OUT/manifest.txt"
