# Fragment training stop and weight cleanup

Date: 2026-12-13 (Asia/Shanghai)

## Stop status

- All project training, inference, evaluation, and the checkpoint-boundary watcher were stopped at the user's request. A final `nvidia-smi` query showed no compute processes on either A800.
- The tier-prior validation inference had already finished successfully: 64/64 samples in each arm, both process exit codes 0.
- The first staged-launch attempt (`fragment_staged_training_20261212_default`) failed before training because `torchrun` resolved to a user-site entry point without PyTorch. No model weights were written there.
- The retry (`fragment_staged_training_20261212_default_retry1`) used the then-current launcher commit `d1937ee`. Its stage-1 command had `--epochs 48`. Inspection of `src/train.py` showed that `--initialize-from-base` loads weights but starts the epoch counter at zero, so 48 meant 48 actual epochs. The process was stopped before stage 1 finished; stages 2 and 3 never started.
- The retained `latest.pt` records epoch 11, batch 578, global step 10500; `best.pt` is validation-selected at epoch 10 with validation loss 2.9501518354. Training therefore completed 11 epochs and part of the 12th before it was stopped. `best.pt`, `latest.pt`, `last_epoch.pt`, configs, console output, and run metadata remain in the run directory.
- The default launcher correction was committed and pushed as `facdc53`: initialization from Base36 now sets stage 1's target to 12; subsequent stage targets are cumulative from each selected warm-start checkpoint. This corrected launcher was not run after the user requested stopping.

## Weight cleanup

Removed 18 redundant `checkpoint_step_*.pt` snapshots (1,179,627,894 bytes total, about 1.10 GiB). These snapshots were from mutable run directories that retain final or validation-selected checkpoints. Their SHA256 hashes and paths are recorded in the server-side manifests:

- `checkpoints/decoders/weight_cleanup_20261213_manifest.txt`
- `checkpoints/decoders/weight_cleanup_20261213_manifest_part2.txt`

Removed files were limited to step snapshots under:

- `checkpoints/decoders/fragment_staged_training_20261212_default_retry1/01_fragment_pretrain` (3)
- `checkpoints/decoders/fragment_tier_prior_pilot_20261212/control/train_epoch13` (3)
- `checkpoints/decoders/fragment_tier_prior_pilot_20261212/tier_prior/train_epoch13` (3)
- `checkpoints/decoders/base36_fragment_peak_async_20261210/seed42/joint_from_start` (3)
- `checkpoints/decoders/base36_fragment_relation_consistency_20261212/training/seed42_consistency_weighted` (3)
- `checkpoints/encoders/pretrained_rebuild_batch512` (3)

The immutable Base36 archive was not modified; all 12 of its `checkpoint_step_*.pt` files remain. All best/latest/last-epoch/epoch checkpoints, predictions, metrics, configurations, and logs remain. The stopped staged run's `pipeline_status.txt` now reads `stopped_by_user`.
