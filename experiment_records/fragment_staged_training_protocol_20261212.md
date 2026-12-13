# Staged fragment branch training protocol

## Status

**Superseded on 2026-12-13** by [the four-stage repair plan](fragment_branch_repair_plan_20261213.md). This file preserves the earlier three-stage, validation-based protocol as historical context; do not use it to launch new work. The immutable Base36 checkpoint remains unchanged.

## Why stage the optimization

The historical `cascade_supervised` objective sends both `L_diff` and fragment supervision gradients through the fragment-to-parent correction path. Freezing the Base36 denoiser and spectrum encoder does not isolate the fragment branch. The staged modes below make the objective and trainable modules explicit.

## Training stages

All stages use `cascade_supervised`, the third-subset annotated train/validation data, and the same candidate annotations. The spectrum encoder and Base36 denoising backbone remain frozen. Stage transitions use separate run directories and initialize weights from the previous selected checkpoint; optimizers are freshly initialized.

| CLI stage | Trainable modules | Optimized objective | Checkpoint selection |
|---|---|---|---|
| `fragment_pretrain` | Fragment relation/local graph encoder only | Raw fragment supervision loss; `L_diff` is excluded from the backward objective. A zero-valued parameter anchor preserves DDP participation without changing the loss. | Validation on the same fragment objective; retain component metrics and evidence coverage. |
| `corrector_train` | Parent-edge correction module only | `L_diff`; the spectrum encoder, denoising backbone, fragment encoder, and peak time gate are frozen. | Validation `L_diff` / total objective and decoded paired validation metrics. |
| `joint_finetune` | Fragment encoder, correction module, and peak time gate | Existing joint objective `L_diff + cascade_fragment_weight * L_fragment`. | Validation joint objective plus decoded paired validation metrics. |

For any new cascade run, omitting `--training-stage` selects `fragment_pretrain`. Use `--training-stage legacy` only to reproduce historical cascade training. Non-cascade training such as Base36 continues to use the legacy objective. The canonical entry point for a complete new fragment experiment is `experiment_records/run_fragment_staged_training.sh`; it trains the three stages sequentially and uses each stage's validation-selected checkpoint to initialize the next. Each run records `train.training_stage` and effective freeze flags in `run_config.yaml`. The evaluator metrics include raw `L_fragment_raw` alongside the existing weighted `L_relation` and `L_total`.

## Interpretation and gates

- A low fragment training loss alone does not establish that annotations are chemically correct; the candidates are hypotheses and may be ambiguous.
- Use validation fragment relation/local-graph losses, projected-edge precision/recall/Brier, support coverage, and across-checkpoint stability to diagnose the isolated fragment branch.
- The requested default pipeline completes all three training stages, with validation selecting checkpoints and recording evidence quality and corrected/newly-wrong/net changes at each stage. Stop only on a failed stage (invalid metrics, missing checkpoint, or process failure); do not evaluate test data or MCES during training.

## Default launch (after the active paired inference is complete)

Use the canonical persistent launcher with a unique run ID. It writes outputs under `checkpoints/decoders/fragment_staged_training_<run-id>/`, runs both GPUs sequentially through all three stages, and uses validation to select each stage's checkpoint. The configured durations are 12 fragment-pretrain epochs, 12 corrector epochs, then 4 joint epochs. `--initialize-from-base` starts the new stage's epoch counter at zero, so stage 1 targets epoch 12; later phases target 12 and 4 epochs beyond their selected warm-start checkpoint. It does not load test annotations. Example:

```bash
bash experiment_records/run_fragment_staged_training.sh <run-id>
```

To resume after stage 1 has a validation-selected checkpoint, pass it as the optional second argument to continue with stages 2 and 3 in a new output directory:

```bash
bash experiment_records/run_fragment_staged_training.sh <new-run-id> <stage1-best.pt>
```

When initializing from an epoch checkpoint, `--epochs` is the target cumulative epoch number; the launcher reads each selected checkpoint epoch and adds the configured stage duration. It records source checkpoint/data hashes, GPU snapshot, exact commands, process IDs, runtimes, and stage status. The parent launcher is detached with `nohup`; after a failure, use the recorded `latest.pt` and the exact command in that stage's manifest to resume with a fresh run directory and `--initialize-from-checkpoint`.
