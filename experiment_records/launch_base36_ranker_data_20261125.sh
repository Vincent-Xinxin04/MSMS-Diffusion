#!/usr/bin/env bash
set -euo pipefail

cd /hpc2hdd/home/qxiao183/liudexin/MSMS-Diffusion
mode="${1:?expected smoke, train, or validation}"
stage=checkpoints/runs/base24_attention_freeze8_unfreeze4_seed42/joint36/seed42/global_only
checkpoint="$stage/checkpoint_epoch36.pt"
root=checkpoints/runs/base36_ranker_data_20261125
data_dir="data/Processed data/NIST20_third_subset"
python_bin=/hpc2hdd/home/qxiao183/anaconda3/envs/dexinliu_MSDiffusion/bin
export OMP_NUM_THREADS=1
case "$mode" in
  smoke) split=train; limit=4; gpus=(1 2 3 4); out="$root/smoke_train4" ;;
  train) split=train; limit=1000; gpus=(1 2 3 4); out="$root/train1000_100cand32" ;;
  train_spread) split=train; limit=1000; gpus=(1 2 3 4); data_dir="$root/spread_train_data"; out="$root/train_spread1000_100cand32" ;;
  validation) split=validation; limit=876; gpus=(1 2 3 4); out="$root/validation876_100cand32" ;;
  *) echo "unknown mode: $mode" >&2; exit 2 ;;
esac
test -s "$checkpoint"
exec "$python_bin/python" -m src.run_top10_nist20 \
  --stage "$stage" --checkpoint "$checkpoint" \
  --data-dir "$data_dir" \
  --output-dir "$out" --gpus "${gpus[@]}" --split "$split" --seed 42 \
  --samples-per-input 100 --final-step-attempts 32 \
  --max-samples "$limit" --skip-mces
