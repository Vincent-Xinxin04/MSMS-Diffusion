#!/usr/bin/env bash
set -euo pipefail

cd /hpc2hdd/home/qxiao183/liudexin/MSMS-Diffusion
root=checkpoints/runs/base36_precursor_role_ablation_20261125
control="$root/control/validation200_100cand32/validation_top100.json"
treatment="$root/treatment/validation200_100cand32/validation_top100.json"
python_bin=/hpc2hdd/home/qxiao183/anaconda3/envs/dexinliu_MSDiffusion/bin

for attempt in $(seq 1 240); do
  if [[ -s "$control" && -s "$treatment" ]]; then
    break
  fi
  for entry in "control:1953678:$control" "treatment:1953679:$treatment"; do
    IFS=: read -r arm pid output <<< "$entry"
    if [[ ! -s "$output" ]] && ! kill -0 "$pid" 2>/dev/null; then
      echo "$arm sampling ended without a complete candidate file; inspect $root/$arm/validation_launcher.log" >&2
      exit 1
    fi
  done
  sleep 60
done
if [[ ! -s "$control" || ! -s "$treatment" ]]; then
  echo "validation sampling did not finish within four hours" >&2
  exit 1
fi

"$python_bin/python" -m src.paired_candidate_audit \
  --control "$control" --treatment "$treatment" \
  --output "$root/validation200_paired.json"
bash experiment_records/evaluate_precursor_role_validation_20261125.sh control
bash experiment_records/evaluate_precursor_role_validation_20261125.sh treatment
