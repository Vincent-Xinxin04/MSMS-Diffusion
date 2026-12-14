# Stage-3 trust-gate refinement experiment plan — 2026-12-14

## Why this follow-up

The staged fragment experiment (`fragment_pipeline_stage2_stage3_diag`) improved the saved Base36 100-candidate pool oracle only from the historical 85/885 to 90/885, while reducing ranked exact hits from Base36 17/49/66 to 13/36/61. Its full-validation teacher-forced audit found 21 fixes versus 5 harms at `t=100`, but 32/35 at `t=300` and 1/2 at `t=20`. Support precision was only about 0.09–0.10 while recall was about 0.91–0.94.

The current staged checkpoint uses a trained per-peak time gate but leaves the per-edge `correction_trust_gate` disabled. This experiment tests that existing per-edge trust module on the newer staged model, where it can use timestep, support, cross-boundary evidence, bond-evidence entropy, base/evidence disagreement, and parent-mapping uncertainty. The older 2026-12-09 trust-gate experiment was mixed/negative (14/43/54 versus 14/42/56 and pool 79 versus 78); this follow-up is a new initialization on the newer partial-Sinkhorn staged checkpoint, not a claim that the old result should be repeated unchanged.

## Single-variable treatment

- Parent: stage-3 `latest.pt` from `checkpoints/decoders/fragment_pipeline_20261214_stage2_stage3_diag/03_projection_corrector/`, SHA-256 `ed9dbf64a5a4a21516e56b3fad776c5e45f6bcf8f16a243ca1f7acbdd57191d0`.
- Enable `model.correction_trust_gate_enabled=true` and `model.correction_trust_gate_train_only=true`.
- Train only `correction_trust_gate`; freeze Base36 diffusion, spectrum encoder, fragment encoder, per-peak time gate, and edge corrector. The gate's zero-initialized final layer makes initialization an identity correction multiplier.
- Train on third-subset raw `train.json` with `train_references.json.gz`, seed 42, two GPUs, batch 32/GPU, **16 additional epochs** (the parent is at cumulative epoch 24, so the CLI target `--epochs` must be 40), AdamW LR `1e-4`, warmup 90 steps. The CLI's `--epochs` is a cumulative endpoint, not an increment. No validation split or test data enters training. Save epoch checkpoints and sparse step checkpoints; write no server logs.
- Preserve the parent stage-3 checkpoint and Base36 checkpoint unchanged. Use one experiment directory with separate training and test-evaluation subdirectories.

## Launch note

The first launch attempt did not train: `--epochs 16` was interpreted as a cumulative endpoint below the parent checkpoint's epoch 24, so the epoch loop was empty. A separate launcher attempt also exposed that the shell's `torchrun` entry point used a user-local Python without PyTorch. The empty metrics artifact was removed; no model checkpoint was written or altered. The corrected launch used the Conda environment's `python -m torch.distributed.run` and `--epochs 40`. It reached the epoch-25 checkpoint (`global_step=11300`, 16 additional epochs planned), with both GPUs active. Per user instruction, this follow-up was stopped before completion and all `.pt` files in its training directory were deleted; its run config and metrics record remain for audit. The untouched stage-2 and stage-3 parent checkpoints remain preserved. No server console logs were written.

## Evaluation and decision gate

After the predeclared epoch-16 checkpoint is fixed, evaluate once on all 885 third-subset test spectra: seed 42, 100 candidates per spectrum, up to 32 final-step attempts, connected filtering on, formula-guided repair off, bond-presence bias 0, cached single-condition encoding, and MCES skipped. Compare Top1/5/10 and candidate-pool oracle with both this parent stage-3 result (13/36/61; oracle 90) and immutable Base36 (17/49/66; prior oracle 85). FRIGID-FT is 85/107/119 on the full 885 denominator, with 499 unsupported spectra counted as failures.

Keep the gate checkpoint only as an experimental artifact unless it improves on the parent without regressing Top-5/Top-10 and reaches at least the immutable Base36 ranking. It cannot solve the overall FRIGID target by itself if the candidate oracle stays below 120/885: no reranker can place a missing true structure into the top 5 or top 10. Do not launch stage 4 or a reranker from this experiment. Record every outcome and retain failed-run artifacts; do not tune the gate against test results.
