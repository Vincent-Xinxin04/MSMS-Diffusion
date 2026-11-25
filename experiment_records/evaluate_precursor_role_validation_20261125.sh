#!/usr/bin/env bash
set -euo pipefail

cd /hpc2hdd/home/qxiao183/liudexin/MSMS-Diffusion
arm="${1:?expected control or treatment}"
case "$arm" in
  control|treatment) ;;
  *) echo "unknown arm: $arm" >&2; exit 2 ;;
esac
run_dir="checkpoints/runs/base36_precursor_role_ablation_20261125/$arm"
prediction="$run_dir/validation200_100cand32/validation_top100.json"
test -s "$prediction"
python_bin=/hpc2hdd/home/qxiao183/anaconda3/envs/dexinliu_MSDiffusion/bin

exec "$python_bin/python" -m src.compare_baselines_nist20 \
  --data-dir "data/Processed data/NIST20_third_subset" \
  --split validation --max-samples 200 \
  --comparison-dir "$run_dir/unified_validation200" \
  --phase evaluate --ours-output "$prediction" \
  --top-k 10 --gpus 1 --models --workers 8
