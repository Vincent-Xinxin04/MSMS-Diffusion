#!/usr/bin/env bash
set -Eeuo pipefail

ROOT=/hpc2hdd/home/fye374/LDX/MSMS-Diffusion
STAGE3="$ROOT/checkpoints/decoders/fragment_pipeline_20261214_stage2_stage3_diag/03_projection_corrector"
ANN="$ROOT/data/Processed data/NIST20_third_subset/annotation_data/validation_annotation.jsonl.gz"
OUT="$ROOT/checkpoints/decoders/fragments/explicit_positive_t100_followup_20261215/input68_full_edges"

cd "$ROOT"
source /opt/miniconda3/etc/profile.d/conda.sh
conda activate dexinliu_MSDiffusion
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
for path in "$STAGE3/run_config.yaml" "$STAGE3/latest.pt" "$ANN"; do
  [[ -s "$path" ]] || { echo "Missing input: $path" >&2; exit 2; }
done
[[ ! -e "$OUT" ]] || { echo "Refusing to overwrite $OUT" >&2; exit 3; }
mapfile -t GPU_IDS < <(nvidia-smi --query-gpu=index --format=csv,noheader | sed 's/[[:space:]]//g')
[[ "${#GPU_IDS[@]}" -ge 2 ]] || { echo "Expected at least two GPUs" >&2; exit 4; }
for gpu in "${GPU_IDS[0]}" "${GPU_IDS[1]}"; do
  free=$(nvidia-smi --id="$gpu" --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ')
  [[ "$free" =~ ^[0-9]+$ && "$free" -ge 50000 ]] || {
    echo "GPU $gpu has ${free:-unknown} MiB free, below 50000 MiB" >&2; exit 5;
  }
done
mkdir -p "$OUT"
printf 'status=running\ninput_index=68\ngpus=%s,%s\ntimesteps=75,100,125\n' \
  "${GPU_IDS[0]}" "${GPU_IDS[1]}" > "$OUT/manifest.txt"
sha256sum "$STAGE3/latest.pt" "$ANN" >> "$OUT/manifest.txt"

run_arm() {
  local arm="$1" gpu="$2" enabled="$3"
  CUDA_VISIBLE_DEVICES="$gpu" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
    python -m src.audit_fragment_correction \
      --config "$STAGE3/run_config.yaml" --checkpoint "$STAGE3/latest.pt" \
      --annotations "$ANN" --output "$OUT/$arm.json" \
      --shard-index 0 --num-shards 1 --max-samples 69 \
      --timesteps 75 100 125 --diagnostic-input-index 68 \
      --set model.signed_fragment_evidence_enabled=false \
            model.explicit_positive_fragment_guidance_enabled="$enabled" \
            model.explicit_positive_fragment_guidance_weight=2.0 \
            model.explicit_positive_fragment_guidance_min_t=0.15 \
            model.explicit_positive_fragment_guidance_max_t=0.25 \
      > "$OUT/$arm.log" 2>&1
  printf 'exit=0\nfinished=%s\n' "$(date -Is)" > "$OUT/$arm.status.txt"
}

run_arm control "${GPU_IDS[0]}" false & p0=$!
run_arm treatment "${GPU_IDS[1]}" true & p1=$!
s0=0; s1=0
wait "$p0" || s0=$?; wait "$p1" || s1=$?
printf 'control_exit=%s\ntreatment_exit=%s\n' "$s0" "$s1" >> "$OUT/manifest.txt"
[[ $s0 -eq 0 && $s1 -eq 0 ]] || { echo 'status=failed' >> "$OUT/manifest.txt"; exit 6; }

python - "$OUT" <<'PY'
import json,pathlib,sys
out=pathlib.Path(sys.argv[1]); result={}
for arm in ('control','treatment'):
  payload=json.loads((out/f'{arm}.json').read_text())
  spectra=[r for r in payload['per_spectrum'] if int(r['input_index'])==68]
  result[arm]={}
  for row in spectra:
    edges=row['edge_diagnostics']
    if edges is None: raise SystemExit(f'{arm}: full edge diagnostics missing at t={row["timestep"]}')
    true_edges=[e for e in edges if int(e['truth_class'])!=0]
    result[arm][str(row['timestep'])]={
      'num_atoms':max(max(e['atom_i'],e['atom_j']) for e in edges)+1 if edges else 0,
      'num_pairs':len(edges),'true_bonds':len(true_edges),
      'true_bond_support':[{k:e[k] for k in ('atom_i','atom_j','element_i','element_j','truth_bond','support','base_class','guided_class','base_probabilities','guided_probabilities','explicit_positive_correction','edge_mapping_confidence','edge_local_bond_presence_confidence','edge_local_bond_confidence','edge_supporting_peak_count','edge_cross_peak_consistency','edge_evidence')} for e in true_edges],
      'top_supported_false_edges':sorted([
        {k:e[k] for k in ('atom_i','atom_j','element_i','element_j','truth_bond','support','base_class','guided_class','base_probabilities','guided_probabilities','explicit_positive_correction','edge_mapping_confidence','edge_local_bond_presence_confidence','edge_local_bond_confidence','edge_supporting_peak_count','edge_cross_peak_consistency','edge_evidence')}
        for e in edges if int(e['truth_class'])==0 and float(e['support'])>0
      ],key=lambda e:e['support'],reverse=True)[:20],
    }
(out/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({arm:{t:{'pairs':v['num_pairs'],'true_bonds':v['true_bonds'],'true_supported':sum(float(e['support'])>0 for e in v['true_bond_support'])} for t,v in rows.items()} for arm,rows in result.items()},indent=2))
PY
sha256sum "$OUT/control.json" "$OUT/treatment.json" "$OUT/summary.json" >> "$OUT/manifest.txt"
printf 'status=complete\nfinished=%s\n' "$(date -Is)" >> "$OUT/manifest.txt"
