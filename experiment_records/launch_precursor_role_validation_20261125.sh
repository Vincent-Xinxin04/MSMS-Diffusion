#!/usr/bin/env bash
set -euo pipefail

cd /hpc2hdd/home/qxiao183/liudexin/MSMS-Diffusion
arm="${1:?expected control or treatment}"
case "$arm" in
  control) gpus=(1 2) ;;
  treatment) gpus=(3 4) ;;
  *) echo "unknown arm: $arm" >&2; exit 2 ;;
esac
export OMP_NUM_THREADS=1
run_dir="checkpoints/runs/base36_precursor_role_ablation_20261125/$arm"
python_bin=/hpc2hdd/home/qxiao183/anaconda3/envs/dexinliu_MSDiffusion/bin

exec "$python_bin/python" -m src.run_top10_nist20 \
  --stage "$run_dir" --checkpoint "$run_dir/checkpoint_epoch14.pt" \
  --data-dir "data/Processed data/NIST20_third_subset" \
  --output-dir "$run_dir/validation200_100cand32" \
  --gpus "${gpus[@]}" --split validation --seed 42 \
  --samples-per-input 100 --final-step-attempts 32 \
  --max-samples 200 --skip-mces
