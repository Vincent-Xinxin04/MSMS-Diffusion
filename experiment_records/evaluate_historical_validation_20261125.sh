#!/usr/bin/env bash
set -euo pipefail

cd /hpc2hdd/home/qxiao183/liudexin/MSMS-Diffusion
python_bin=/hpc2hdd/home/qxiao183/anaconda3/envs/dexinliu_MSDiffusion/bin
run_dirs=(
  checkpoints/runs/base36_local_nodes_control_20261124/seed42/cascade_supervised
  checkpoints/runs/base36_local_nodes_supervised_20261124/seed42/cascade_supervised
  checkpoints/runs/base36_graph_trust_control_20261124/seed42/cascade_supervised
  checkpoints/runs/base36_graph_trust_treatment_20261124/seed42/cascade_supervised
)

for run_dir in "${run_dirs[@]}"; do
  prediction="$run_dir/validation200_100cand32/validation_top100.json"
  test -s "$prediction"
  "$python_bin/python" -m src.compare_baselines_nist20 \
    --data-dir "data/Processed data/NIST20_third_subset" \
    --split validation --max-samples 200 \
    --comparison-dir "$run_dir/unified_validation200_mces" \
    --phase evaluate --ours-output "$prediction" \
    --top-k 10 --gpus 1 --models --workers 8
done
