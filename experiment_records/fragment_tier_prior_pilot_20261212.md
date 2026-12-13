# Fragment evidence tier prior pilot (validation only)

## Status

Planned single-variable pilot. No test set or MCES is used. This pilot changes only the local fragment-candidate prior used by the local graph supervision loss; relation loss, candidate pool, model initialization, data, optimizer, and inference settings are held fixed.

The evidence tier is ordinal metadata, not a calibrated probability: direct subgraph hypotheses and explicit precursor hypotheses have priority 0, local-transfer hypotheses priority 1, and motif-supported rearrangement hypotheses priority 2. The treatment multiplies each candidate's existing local-graph prior by `exp(-0.5 * priority)`. Missing/invalid tier metadata is neutral. The default decay `0.0` preserves historical behavior. No tier weighting is added to relation loss or inference-time reranking.

## Pre-registered design

| Item | Setting |
|---|---|
| Control | `fragment_evidence_tier_prior_decay=0.0` |
| Treatment | `fragment_evidence_tier_prior_decay=0.5` |
| Initialization | `checkpoints/decoders/base36_fragment_peak_async_20261210/seed42/joint_from_start/last_epoch.pt` for both arms |
| Training split | Third-subset `train_annotation.jsonl.gz`; first 32 batches, batch size 32, one incremental epoch (checkpoint starts at epoch 12; CLI target epoch is 13) |
| Checkpoint selection | First 2 validation batches (64 records) only |
| Validation inference | Existing fixed `validation_first64.jsonl`, source indices 0–63; 100 candidates/spectrum, 32 final attempts, seed 43, common random numbers |
| GPUs | Control on GPU 0; treatment on GPU 1; training arms run concurrently, then inference arms run concurrently |
| Excluded | Test set, MCES, MIST, candidate-pool changes, reranker |
| Output | `checkpoints/decoders/fragment_tier_prior_pilot_20261212/` |

Scale-up gate: treatment must add at least 2 Top-1 hits over control on the 64-spectrum validation slice, with no Top-5 or Top-10 regression. Otherwise retain the pilot artifacts and stop this direction. This small slice is directional evidence only.

## Code and data lineage

The loader exposes the existing `candidate_evidence_tier` and `evidence_tier_priority` fields to the fragment relation encoder. `_candidate_quality` applies the optional soft prior. Training starts from the same fragment checkpoint with optimizer reset. The run script records the exact code commit and SHA256 digests for configuration, checkpoint, annotations, validation input, and reference file in the output directory before training.

The persistent launcher is `experiment_records/run_fragment_tier_prior_pilot_20261212.sh`. It writes arm consoles, PIDs, pair status, checkpoints, predictions, and status files under the output directory. Recover/inspect with:

```bash
cd /hpc2hdd/home/fye374/LDX/MSMS-Diffusion
cat checkpoints/decoders/fragment_tier_prior_pilot_20261212/final_status.txt
cat checkpoints/decoders/fragment_tier_prior_pilot_20261212/train_pair_status.txt
cat checkpoints/decoders/fragment_tier_prior_pilot_20261212/sample_pair_status.txt
```

The launcher disables Python user-site packages so the conda environment's NumPy/SciPy are used instead of incompatible versions under `~/.local`. Initial attempts exited before training due to script-style module resolution, user-site NumPy shadowing conda NumPy, and omitted explicit annotation CLI paths. A later attempt completed its setup but passed `--epochs 1` to a checkpoint already at epoch 12, so the epoch loop was empty and no new checkpoint was written; its artifacts are preserved under the original `control/train` and `tier_prior/train` directories. Logs/status snapshots for the earlier failures are under `attempt1_launch_errors/`, `attempt2_environment_error/`, and `attempt3_missing_data_args/`. The actual one-epoch rerun writes to new `train_epoch13` directories so none of these records are overwritten.

If interrupted during training, each arm's latest checkpoint is in its `train_epoch13/latest.pt`; do not blindly relaunch the pair. Inspect status and resume only the incomplete arm after confirming no matching process exists. If evaluation is interrupted, use the saved per-spectrum progress/state files and the recorded exact command in each console/manifest; avoid duplicate inference.

## Results

### Training and checkpoint selection (completed)

Each arm completed 32 training batches from the same epoch-12 initialization and selected its epoch-13 checkpoint using 64 validation records (2 batches). Training validation metrics are in each arm's `train_epoch13/eval_metrics.json`.

| Arm | Decay | Best epoch | Validation loss | Validation samples | Peak memory |
|---|---:|---:|---:|---:|---:|
| Control | 0.0 | 13 | 0.55355519 | 64 | 27.36 GiB |
| Tier prior | 0.5 | 13 | 0.55392683 | 64 | 27.36 GiB |

The treatment's training validation loss is higher by 0.000372. This is a small training-loss difference, not the pre-registered prediction-quality gate; do not infer a method decision from it. Checkpoints are `control/train_epoch13/best.pt` and `tier_prior/train_epoch13/best.pt`.

### Paired validation inference (running)

Both arms are sampling the same fixed 64-spectrum validation slice using 100 candidates per spectrum, 32 final attempts, seed 43, and common random numbers. They run on GPU 0 and GPU 1 in parallel. Current process IDs and live status are in `sample_pair_status.txt`; predictions and all evaluator metrics will be saved to `control/validation_samples.json` and `tier_prior/validation_samples.json`. No test or MCES is used. The top-level `final_status.txt` may still contain the previous failed-attempt status until the active launcher completes; use the current sample PIDs, consoles, and pair status as the authority while it runs.

Pending inference results: report full-denominator Top-1/5/10 counts, project metrics, coverage/failures, inference time, and paired corrected/newly-wrong/net counts. Apply the pre-registered scale-up gate only after both complete.
