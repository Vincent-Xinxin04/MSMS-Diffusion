# Fragment branch repair and four-stage training plan

Date: 2026-12-13 (Asia/Shanghai)
Status: implementation prepared locally; no training or evaluation launched.

## Locked starting point and intent

- Keep the existing Base36 checkpoint (`17/49/66`) immutable as the comparison and fallback.
- Use only the NIST20 third-subset data. The planned Base36 stage is a separate reproducibility run; it writes under the new experiment directory and cannot replace the retained checkpoint.
- Fragment stages 2–4 do not use validation for model selection. Stage 1 follows the historical Base36 reproduction recipe, including its configured checkpoint selection. Stage 3 automatically runs the established full-test comparison (885 spectra, 100 candidates, 32 final-step attempts, connected candidates, seed 42; MCES skipped) and pauses so the effect can be compared with locked Base36. Record that test results are being used during development.
- Do not start any process until explicitly instructed. Stage 3 is the decision boundary: inspect its test result against locked Base36 before deciding whether stage 4 unfreezes either or both Base36 modules.
- No candidate-pool changes and no reranker changes are part of this plan.

## Four training stages

| Stage | Initialization and trainable modules | Objective and schedule |
|---|---|---|
| 1. Base36 | Reproduce the existing Base36 recipe in a new run directory from the designated pretrained encoder and third-subset split. Existing `17/49/66` weights remain untouched. | Historical Base36 schedule and its own checkpointing. This is the separate Base36 anchor for the new run. |
| 2. Fragment branch | Initialize from the stage-1 Base36 checkpoint. Freeze the spectrum encoder and Base diffusion. Train fragment graph, local bonds, mapping and evidence modules for 12 epochs. | `fragment_pretrain`: fragment-supervision objective only; no denoising loss or projection loss. Base learning rate is the configured `train.lr`; optimizer is fresh. |
| 3. Mapping, projection and corrector | Warm-start stage 2; freeze the encoder and Base diffusion. Train local-to-parent query/key mapping projections, peak gate and edge corrector for 12 additional epochs; keep the learned local-fragment structure fixed. | `projection_corrector`: `L_diff + L_projection`, where projection presence is supervised only on atom pairs covered by retained annotated fragment mappings, and bond type only on supported true bonds. Optimizer is fresh. After training, run the fixed 885-spectrum test comparison and pause. |
| 4. Joint fine-tuning | Warm-start stage 3 for four additional epochs. Always train fragment branch and corrector. Independently choose whether to unfreeze the spectrum encoder, Base diffusion, both, or neither after reviewing stage-3 evidence. | `joint_finetune`: diffusion objective + weighted local-fragment objective + projection objectives. Fragment/corrector LR follows `train.lr`; optional Base diffusion and encoder use separate configured LRs. Optimizer is fresh. |

Every phase transition initializes model weights from the preceding checkpoint and resets AdamW state. The LR warmup counter is therefore reset too and is computed from the remaining epochs in the current phase, rather than cumulative epoch number. Mid-phase resume restores optimizer state and the separate warmup counter.

## Loss and mapping decisions

1. **Atom mapping loss:** `fragment_mapping_loss_weight=0.5`; the direct mapping CE is included in the local fragment objective. Mapping metrics remain separately logged. In stage 2 it updates the local fragment mapping head; in stage 3 the direct projection losses also backpropagate through the enabled query/key mapping projections.
2. **True bonds missing from current projection:** use `projected_edge_presence_loss_scope=annotation_pairs`. A bond receives presence supervision when its atom pair lies within an annotated mapped fragment, even if current predicted support is zero. Pairs not jointly observed in an annotated fragment remain unknown, rather than being labeled as negatives. Conditional bond-type loss remains restricted to supported true bonds.
3. **Collisions:** use `partial_sinkhorn` with an explicit unmatched destination, iterative parent-atom capacity prices, and a final capacity clamp. Top-k extraction does not row-renormalize away unmatched mass. Collision excess and unmatched fraction are logged. Separate peaks may map to overlapping parent atoms; the capacity constraint applies within each peak/slot assignment.
4. **Valence:** enable the differentiable cascade valence projection after the fragment correction, with the existing valence weight and three correction iterations. Remove the experiment wrapper override that previously forced it off.
5. **Support gate:** multiply logit residuals by the continuous Poisson-union support gate `1-exp(-support)`. This suppresses unsupported corrections and retains a derivative at zero support, unlike a hard threshold.
6. **Candidate reliability:** keep precursor candidates out of fragment supervision; combine existing mass/completeness/topology/mapping-count quality factors with the ordinal evidence-tier prior `exp(-0.5 * priority)`. The tier prior is a weak heuristic, not a calibrated probability. Relation targets use reliability-weighted observations and downweight disagreement.

## Local atom and edge capacity

Read-only streaming scan of the server annotation set, applying the loader's first-16 candidate and mapping selection:

| Split | Retained mapping lists | More than 32 atoms | More than 48 atoms | Maximum observed |
|---|---:|---:|---:|---:|
| Train | 1,187,892 | 59,790 (5.033%) | 9,807 (0.826%) | 77 |
| Validation | 37,646 | 1,668 (4.431%) | 273 (0.725%) | 68 |

Some retained candidates contain at least one mapping above the limit: train 5.597% above 32 versus 0.926% above 48; validation 4.988% versus 0.818%. Use 48 local atom slots and 160 local-edge slots. This covers over 99% of loader-retained mapping occurrences while limiting the quadratic memory increase versus 32 nodes; mappings above 48 are counted as excluded supervision, not treated as complete. The larger capacity is a measured coverage tradeoff, not a proven accuracy gain.

## Code and run safeguards

- New experiments are isolated under `checkpoints/decoders/fragment_pipeline_<run-id>/`; each stage has its own child directory. No top-level `logs/` is created.
- The launcher runs detached with `nohup`, uses the requested GPU list (default IDs 0 and 1), records commands, code/config/data/checkpoint hashes and stage statuses, and refuses to overwrite a non-empty experiment directory.
- The launcher runs a full 885-spectrum test evaluation after stage 3, then pauses. Stage 4 requires an explicit continuation command with independent encoder and Base-diffusion unfreeze booleans.
- Stage 2/3 use train annotations only; the test split is not supplied to the training loader. Evaluation reads test references only after candidate generation.
- Per-phase warm-start checkpoint loading ignores only newly initialized fragment/corrector module prefixes when importing the Base36 checkpoint. Other missing/unexpected Base36 weights remain fatal.
- Do not delete the existing Base36 or pretrained encoder checkpoints as part of these runs.

## Static checks performed

- Python source compilation passed for all modified Python files.
- `git diff --check` passed.
- The staged launcher's Bash syntax passed using Git Bash `bash -n`.
- No unit suite, training, inference or evaluation was run during this implementation pass.

## Known limitations

- The new partial matching, evidence reliability weights, projection losses and support gate have not yet been trained or evaluated together. Their effect is an experiment, not an established improvement.
- 48 nodes still excludes about 0.8–0.9% of retained mappings; the training log should report this count.
- Stage 3's test comparison is an internal development decision and reuses the test set; do not present it as an untouched generalization estimate.
