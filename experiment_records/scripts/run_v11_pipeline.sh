#!/usr/bin/env bash
set -euo pipefail

cd /hpc2hdd/home/fye374/LDX/MSMS-Diffusion
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=4

PY=/hpc2hdd/home/fye374/.conda/envs/dexinliu_MSDiffusion/bin/python
TR="data/Processed data/NIST20_third_subset/annotation_data/train_annotation.jsonl.gz"
VA="data/Processed data/NIST20_third_subset/annotation_data/validation_annotation.jsonl.gz"
BASE="checkpoints/v8_4class/stage1c_joint_55ep/ema_best.pt"
OUT="checkpoints/v11_4class"
mkdir -p "$OUT"
LOG="$OUT/pipeline.log"

ckpt_epoch() {
  "$PY" -c "import torch; d=torch.load('$1', map_location='cpu', weights_only=False); print(int(d.get('epoch', 0)))"
}

run_ddp() {
  local PORT=$1
  shift
  "$PY" -m torch.distributed.run --nproc_per_node=2 --master_port="$PORT" -m src.train "$@"
}

echo "[$(date '+%F %T')] === v11 CLEAN PIPELINE START (from locked v8_base r=8) ===" | tee -a "$LOG"

# 1. Stage 2A (20 ep): 100% Frozen Stage 1 Encoder & Backbone + 2-layer Peak Adapter + Formula PeakPresence + StructProj(max_t=150)
echo "[$(date '+%F %T')] [v11 Stage 2A] START (20 ep, 2x A800 DDP)" | tee -a "$LOG"
run_ddp 29711 \
  --config configs/v11/stage2a_fragment_pretrain.yaml \
  --train-annotations "$TR" --val-annotations "$VA" \
  --initialize-from-base "$BASE" \
  --use-base-encoder --allow-base-prior-mismatch \
  --epochs 20 \
  --run-dir "$OUT/stage2a_frag_20ep" \
  2>&1 | tee -a "$OUT/stage2a_frag_20ep.log"
echo "[$(date '+%F %T')] [v11 Stage 2A] DONE" | tee -a "$LOG"

# Gate 0: Bit-identical Stage 1 Encoder + Backbone integrity check & Stage 2A validation summary
"$PY" - << 'EOF' | tee -a "$LOG"
import json, torch
s1 = torch.load("checkpoints/v8_4class/stage1c_joint_55ep/ema_best.pt", map_location="cpu", weights_only=False)["model"]
s2 = torch.load("checkpoints/v11_4class/stage2a_frag_20ep/ema_best.pt", map_location="cpu", weights_only=False)["model"]
keys = [k for k in s1 if k.startswith(("global_spectrum_encoder.", "backbone."))]
same = sum(torch.equal(s1[k], s2[k]) for k in keys if k in s2)
print(f"[Gate 0 Integrity] v11 Stage 2A vs v8_base Encoder+Backbone bit-identical: {same}/{len(keys)}")
assert same == len(keys), f"FATAL: Stage 2A drifted {len(keys)-same} Stage 1 weights!"
rows = [json.loads(l) for l in open("checkpoints/v11_4class/stage2a_frag_20ep/epoch_metrics.jsonl") if l.strip()]
v = rows[-1]["validation"]
print(f"[Gate 0 Metrics] ep={rows[-1]['epoch']} L_peak_pres={v.get('L_fragment_peak_presence',0):.4f} "
      f"L_map={v.get('L_mapping',0):.4f} L_lbond={v.get('L_fragment_local_bond',0):.4f} "
      f"pprec={v.get('projection_presence_precision',0):.4f} prec={v.get('projection_presence_recall',0):.4f} "
      f"ptype={v.get('projection_type_accuracy',0):.4f}")
EOF

# 2. Stage 2B (10 ep): Frozen Stage 1 Backbone + Adapter + Low-t AttnAlign (t<=0.45, w=0.03) + PeakBias + KL=0.20
EP2A=$(ckpt_epoch "$OUT/stage2a_frag_20ep/ema_best.pt")
END2B=$((EP2A + 10))
echo "[$(date '+%F %T')] [v11 Stage 2B] START (ep=$EP2A -> $END2B, 2x A800 DDP)" | tee -a "$LOG"
run_ddp 29712 \
  --config configs/v11/stage2b_backbone_adapt.yaml \
  --train-annotations "$TR" --val-annotations "$VA" \
  --initialize-from-checkpoint "$OUT/stage2a_frag_20ep/ema_best.pt" \
  --epochs "$END2B" --no-skip-validation \
  --run-dir "$OUT/stage2b_adapt_10ep" \
  2>&1 | tee -a "$OUT/stage2b_adapt_10ep.log"
echo "[$(date '+%F %T')] [v11 Stage 2B] DONE" | tee -a "$LOG"

# 3. Stage 3 (12 ep): Tight Low-Noise Refinement (t<=0.16, max_t=100) + Full 7-d 4-class ChemState + Self-Refine=0.20
EP2B=$(ckpt_epoch "$OUT/stage2b_adapt_10ep/ema_best.pt")
END3=$((EP2B + 12))
echo "[$(date '+%F %T')] [v11 Stage 3] START (ep=$EP2B -> $END3, 2x A800 DDP)" | tee -a "$LOG"
run_ddp 29713 \
  --config configs/v11/stage3_projection_corrector.yaml \
  --train-annotations "$TR" --val-annotations "$VA" \
  --initialize-from-checkpoint "$OUT/stage2b_adapt_10ep/ema_best.pt" \
  --epochs "$END3" --no-skip-validation \
  --run-dir "$OUT/stage3_corr_12ep" \
  2>&1 | tee -a "$OUT/stage3_corr_12ep.log"
echo "[$(date '+%F %T')] [v11 Stage 3] DONE" | tee -a "$LOG"

echo "[$(date '+%F %T')] === v11 TRAINING PIPELINE COMPLETE ===" | tee -a "$LOG"
