#!/usr/bin/env bash
set -euo pipefail

cd /hpc2hdd/home/qxiao183/liudexin/MSMS-Diffusion
source_run=checkpoints/runs/base36_local_nodes_control_20261124/seed42/cascade_supervised
root=checkpoints/runs/bond_error_on_policy_aligned_class_training_20261125
python_bin=/hpc2hdd/home/qxiao183/anaconda3/envs/dexinliu_MSDiffusion/bin
export OMP_NUM_THREADS=1
test -s "$source_run/checkpoint_epoch13.pt"
for split in train validation; do
  if [[ "$split" == train ]]; then limit=1000; else limit=200; fi
  out="$root/$split"
  mkdir -p "$out"
  pids=()
  for shard in 0 1 2 3; do
    gpu=$((shard % 2))
    CUDA_VISIBLE_DEVICES="$gpu" "$python_bin/python" -m src.audit_bond_error_on_policy \
      --config "$source_run/run_config.yaml" --checkpoint "$source_run/checkpoint_epoch13.pt" \
      --annotations "data/Processed data/NIST20_third_subset/annotation_data/${split}_annotation.jsonl.gz" \
      --output "$out/shard${shard}.npz" --shard-index "$shard" --num-shards 4 \
      --max-samples "$limit" --batch-size 4 --target-step 300 --export-features --align-reference \
      > "$out/shard${shard}.log" 2>&1 &
    pids+=("$!")
  done
  status=0
  for pid in "${pids[@]}"; do wait "$pid" || status=1; done
  if [[ "$status" != 0 ]]; then echo "$split on-policy feature export failed" >&2; exit 1; fi
  echo "$split on-policy feature export complete"
done
