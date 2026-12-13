# Fragment branch repair and four-stage training plan

Date: 2026-12-13 (Asia/Shanghai)
Status: implementation prepared locally; no training or evaluation launched.

## Locked starting point and intent

- Keep the existing Base36 checkpoint (`17/49/66`) immutable as the comparison and fallback.
- Use seed 42 in every fragment stage, matching the tracked run config, the recent speed benchmarks, and the Base36 project baseline.
- Use only the NIST20 third-subset data. Stage 1 reuses the retained Base36 checkpoint by default; optional retraining is explicit and writes under the new experiment directory without replacing the retained checkpoint.
- Fragment stages 2–4 do not use validation for model selection. Stage 1 follows the historical Base36 reproduction recipe, including its configured checkpoint selection. Stage 3 automatically runs the established full-test comparison (885 spectra, 100 candidates, 32 final-step attempts, connected candidates, seed 42; MCES skipped) and pauses so the effect can be compared with locked Base36. Record that test results are being used during development.
- Do not start any process until explicitly instructed. Stage 3 is the decision boundary: inspect its test result against locked Base36 before deciding whether stage 4 unfreezes either or both Base36 modules.
- No candidate-pool changes and no reranker changes are part of this plan.

## Four training stages

| Stage | Initialization and trainable modules | Objective and schedule |
|---|---|---|
| 1. Base36 | Reuse the retained `17/49/66` checkpoint as the immutable parent. Full Base36 retraining is an explicit opt-in only. | No training by default; record checkpoint hash and evaluation reference as the anchor. |
| 2. Fragment branch | Initialize from the stage-1 Base36 checkpoint. Freeze the spectrum encoder and Base diffusion. Train fragment graph, local bonds, mapping and evidence modules for 12 epochs. Compact local-head computation to peaks with at least one usable mapped supervision target; retain the complete spectrum relation graph. | `fragment_pretrain`: fragment-supervision objective only; no denoising loss or projection loss. Base learning rate is the configured `train.lr`; optimizer is fresh. Keep activation recomputation enabled for the first local-bond decode used by message passing; disable it for the final local-bond decode and use sparse local-head computation. If peak-presence loss is enabled, the sparse path automatically falls back to dense computation. |
| 3. Mapping, projection and corrector | Warm-start stage 2; freeze the encoder and Base diffusion. Train local-to-parent query/key mapping projections, peak gate and edge corrector for 12 additional epochs; keep the learned local-fragment structure fixed. | `projection_corrector`: `L_diff + L_projection`, where projection presence is supervised only on atom pairs covered by retained annotated fragment mappings, and bond type only on supported true bonds. Optimizer is fresh. After training, run the fixed 885-spectrum test comparison and pause. |
| 4. Joint fine-tuning | Warm-start stage 3 for four additional epochs. Always train fragment branch and corrector. Independently choose whether to unfreeze the spectrum encoder, Base diffusion, both, or neither after reviewing stage-3 evidence. | `joint_finetune`: diffusion objective + weighted local-fragment objective + projection objectives. Fragment/corrector LR follows `train.lr`; optional Base diffusion and encoder use separate configured LRs. Optimizer is fresh. |

Every phase transition initializes model weights from the preceding checkpoint and resets AdamW state. The LR warmup counter is therefore reset too and is computed from the remaining epochs in the current phase, rather than cumulative epoch number. Mid-phase resume restores optimizer state and the separate warmup counter.

Stage 4 disables final local-bond activation recomputation only when both the Base diffusion and spectrum encoder remain frozen. The two-GPU batch-32 microbenchmark measured a 7.0% speedup at a 20.4 GB allocation increase (peak 50.33 GB of 80 GB). If either module is unfrozen, activation recomputation stays enabled because its extra backward activations have not been profiled under that setting.

## Loss and mapping decisions

1. **Atom mapping loss:** `fragment_mapping_loss_weight=0.5`; the direct mapping CE is included in the local fragment objective. Mapping metrics remain separately logged. In stage 2 it updates the local fragment mapping head; in stage 3 the direct projection losses also backpropagate through the enabled query/key mapping projections.
2. **True bonds missing from current projection:** use `projected_edge_presence_loss_scope=annotation_pairs`. A bond receives presence supervision when its atom pair lies within an annotated mapped fragment, even if current predicted support is zero. Pairs not jointly observed in an annotated fragment remain unknown, rather than being labeled as negatives. Conditional bond-type loss remains restricted to supported true bonds.
3. **Collisions:** use `partial_sinkhorn` with an explicit unmatched destination, iterative parent-atom capacity prices, and a final capacity clamp. Top-k extraction does not row-renormalize away unmatched mass. Collision excess and unmatched fraction are logged. Separate peaks may map to overlapping parent atoms; the capacity constraint applies within each peak/slot assignment.
4. **Valence:** enable the differentiable cascade valence projection after the fragment correction, with the existing valence weight and three correction iterations. Remove the experiment wrapper override that previously forced it off.
5. **Support gate:** multiply logit residuals by the continuous Poisson-union support gate `1-exp(-support)`. This suppresses unsupported corrections and retains a derivative at zero support, unlike a hard threshold.
6. **Candidate reliability:** keep precursor candidates out of fragment supervision; combine existing mass/completeness/topology/mapping-count quality factors with the ordinal evidence-tier prior `exp(-0.5 * priority)`. The tier prior is a weak heuristic, not a calibrated probability. Relation observations retain candidate-reliability weighting; the additional variance/disagreement downweight is disabled because a paired pilot showed no Top-k gain.

## Local atom and edge capacity

Historical fragment runs used 32 local atoms and 64 local edges. A loader-aligned scan of retained mappings found approximate coverage (some uncommon reference-SMILES fallbacks are not counted):

| Split | Mapping coverage with 16 atoms | Mapping coverage with 32 atoms |
|---|---:|---:|
| Train | 61.94% | 95.18% |
| Validation | 62.75% | 95.08% |

Use the historically tested 32/64 capacity. This keeps local bond work smaller than 48/160; mappings above 32 are excluded from local supervision and should be counted in the run manifest.

## Code and run safeguards

- New experiments are isolated under `checkpoints/decoders/fragment_pipeline_<run-id>/`; each stage has its own child directory. No top-level `logs/` is created.
- The launcher runs detached with `nohup`, uses the requested GPU list (default IDs 0 and 1), records commands, code/config/data/checkpoint hashes and stage statuses, and refuses to overwrite a non-empty experiment directory.
- The launcher runs a full 885-spectrum test evaluation after stage 3, then pauses. Stage 4 requires an explicit continuation command with independent encoder and Base-diffusion unfreeze booleans.
- Stage 2/3 use train annotations only; the test split is not supplied to the training loader. Evaluation reads test references only after candidate generation.
- Per-phase warm-start checkpoint loading ignores only newly initialized fragment/corrector module prefixes when importing the Base36 checkpoint. Other missing/unexpected Base36 weights remain fatal.
- Do not delete the existing Base36 or pretrained encoder checkpoints as part of these runs.

## Implementation and static checks

- Stage 2 now computes the frozen Base diffusion node representations required by atom mapping, while skipping its edge-logit head, dynamic edge projection, corrector, and diffusion objective.
- Stage 3 retains the full denoising/correction path for `L_diff`, but projection supervision builds only annotation-pair coverage; it skips local graph matching, local-bond loss, and relation-pair loops.
- The standalone `corrector_train` route now skips fragment-loss construction while retaining denoising/correction for `L_diff`; the active four-stage launcher still uses `projection_corrector` as stage 3.
- The model and loss function now read the same live `cfg.train.training_stage` value. The unreachable duplicate `fragment_pretrain` loss branch was removed.
- The launcher defaults to the retained Base36 checkpoint, uses 32 samples per GPU and four data-loader workers per GPU, enables measured sparse local-head computation only for stage 2, and points to the immutable run config `experiment_records/config_snapshots/base36_fragment_staged_20261213.yaml`. The historical 2026-12-10 experiment snapshot is unchanged.
- All fragment phases pass `train_references.json.gz` explicitly when loading annotation data. This keeps the edge-class prior on the same unique-parent-molecule basis as Base36 instead of recomputing it over repeated spectra.
- Relation targets are clamped to their mathematical `[0,1]` bounds after float32 reliability-weighted averaging, preventing round-off (observed maximum `1.000000238`) from tripping BCE's CUDA target assertion.
- If Base36 retraining is explicitly requested, the launcher now passes and hashes `configs/config.yaml`; the manifest records when the requested GPU count differs from the historical eight-GPU continuation layout.
- Python source compilation, `git diff --check`, and Bash syntax validation passed.
- No unit suite, training, inference or evaluation was run in this pass.

## Known limitations

- The new partial matching, evidence reliability weights, projection losses and support gate have not yet been trained or evaluated together. Their effect is an experiment, not an established improvement.
- 32 nodes excludes a material minority of mappings; report the exact count at loader time and keep the historical capacity for controlled comparison.
- Stage 3's test comparison is an internal development decision and reuses the test set; do not present it as an untouched generalization estimate.
