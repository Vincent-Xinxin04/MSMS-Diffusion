# Stage 3 trust-gate-only pilot (2026-12-15)

## Run

- Parent: immutable full Stage 3 cumulative epoch24 checkpoint, SHA-256 `ed9dbf64a5a4a21516e56b3fad776c5e45f6bcf8f16a243ca1f7acbdd57191d0`.
- Enabled `correction_trust_gate_enabled=true` and `correction_trust_gate_train_only=true`; the training guard verified that only trust-gate parameters were trainable. The Base36 backbone, spectrum encoder, fragment branch, peak-time gate, and edge corrector remained frozen.
- Train-only annotations/references, seed42, two GPUs, batch32/GPU, fresh optimizer, LR `1e-4`, warmup90; cumulative epoch24→25 (452 steps, global step10848→11300). Validation was not used for training or checkpoint selection.
- First launch exited before training because the shell formed `CUDA_VISIBLE_DEVICES="0 1"`; no weight was written. The failed manifest was retained as `launch_attempt_1.txt`. The launcher was corrected to form `0,1` before the successful run.
- Pilot checkpoint SHA-256: `06e6ec1754acc9e26093ee870563795fe93ef6e4547ceed0d318dc58048b2ea5`.

## Paired validation screen

First 100 ordered validation spectra, 20 candidates each, seed42/common random numbers, up to32 final-step attempts, connected filtering, formula repair off, bond bias0, MCES skipped. Two GPUs ran Base36 and the trust-gate pilot concurrently.

| Metric | Base36 | Trust gate |
|---|---:|---:|
| Top1 / Top5 / Top10 | 0 / 3 / 3 | 1 / 2 / 2 |
| Candidate-pool exact hits | 3 | 2 |
| Validity | .620 | .623 |
| Formula match | .3295 | .3480 |
| Formula consistency | .519 | .564 |
| Tanimoto@10 | .3883 | .3772 |
| Morgan Tanimoto@10 | .2664 | .2658 |
| FGSim | .5770 | .5567 |
| MRR@10 | .0133 | .0125 |
| Inference time | 10.54 | 16.60 |

Paired Top1 gained input15; Top5/Top10 lost Base36-only input68 and gained none. The trust gate therefore did not recover the candidate-accuracy regression and reduced candidate-pool hits; do not extend this gate-only run. Formula metrics rose, while exact Top5/10, structural similarities, FGSim and MRR were mixed or lower. This is a small screen, not a test-set result.

## Artifacts

- Runner: `experiment_records/run_stage3_trust_gate_pilot.sh`
- HPC directory: `checkpoints/decoders/fragments/diag/trust1/`; `launch_attempt_1.txt` preserves the failed initial launch, `training/latest.pt` the successful pilot, and `eval100/summary.json` the paired scores.
- Summary SHA-256: `0639f8f58e81d4f4b81c1d936947b4dabe010ca8e867002a98539cd8178080ca`.
- No logs were generated. Original Base36 and Stage 2/3 parent weights remain untouched.
