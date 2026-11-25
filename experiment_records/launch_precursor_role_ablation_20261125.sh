#!/usr/bin/env bash
set -euo pipefail

cd /hpc2hdd/home/qxiao183/liudexin/MSMS-Diffusion
arm="${1:?expected control or treatment}"
case "$arm" in
  control)
    export CUDA_VISIBLE_DEVICES=0,1
    exclude_precursor=false
    ;;
  treatment)
    export CUDA_VISIBLE_DEVICES=0,1
    exclude_precursor=true
    ;;
  *) echo "unknown arm: $arm" >&2; exit 2 ;;
esac
export OMP_NUM_THREADS=1
run_dir="checkpoints/runs/base36_precursor_role_ablation_20261125/$arm"
source_dir="checkpoints/runs/base36_local_nodes_control_20261124/seed42/cascade_supervised"
python_bin=/hpc2hdd/home/qxiao183/anaconda3/envs/dexinliu_MSDiffusion/bin

exec "$python_bin/torchrun" --standalone --nproc_per_node=2 -m src.train \
  --config "$source_dir/run_config.yaml" \
  --train-references "data/Processed data/NIST20_third_subset/annotation_data/train_references.json.gz" \
  --resume "$source_dir/checkpoint_epoch13.pt" \
  --resume-reset-optimizer --resume-restart-epoch \
  --epochs 14 --batch-size 8 --loader-workers 4 \
  --max-train-batches 300 --max-val-batches 32 \
  --checkpoint-every-steps 300 --run-dir "$run_dir" \
  --set "model.fragment_supervision_exclude_precursor=$exclude_precursor"
