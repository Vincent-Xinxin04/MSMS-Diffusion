# Full Stage 3 gold-fragment generation screen (2026-12-15)

## Question

Does the fully trained Stage 3 corrector turn correct local-fragment evidence into better generated candidate accuracy, rather than merely improving isolated bond decisions?

## Protocol

- First 100 ordered validation spectra, 20 candidates per spectrum, seed 42, common random numbers, up to 32 final-step attempts.
- Paired arms: immutable Base36 epoch36 versus the fully trained Stage 3 checkpoint with annotation-derived gold mapping and local bonds injected in place of predicted fragments.
- Two GPUs ran the arms concurrently. Connected-structure filtering was enabled; formula-guided edge repair and bond-presence bias were off/zero. MCES was skipped. Exact accuracy uses InChIKey and the same 100-spectrum denominator.
- This is a small validation diagnostic with intentional label injection, not a deployable result, model selection, or test-set estimate.

## Results

| Metric | Base36 | Stage 3 + gold fragments |
|---|---:|---:|
| Top1 exact hits | 0/100 | 1/100 |
| Top5 exact hits | 3/100 | 3/100 |
| Top10 exact hits | 3/100 | 3/100 |
| Candidate-pool spectra containing exact truth (20 draws) | 3/100 | 3/100 |
| Validity | 0.620 | 0.619 |
| Formula match | 0.3295 | 0.3345 |
| Formula consistency | 0.519 | 0.529 |
| Tanimoto@10 | 0.3883 | 0.3972 |
| Morgan Tanimoto@10 | 0.2664 | 0.2651 |
| FGSim | 0.5770 | 0.5568 |

Paired exact hits: Top1 has one gold-only hit (input index 15) and no Base36-only hit. Top5 and Top10 have the same three hits in both arms. Thus, on this small screen, gold evidence did not increase candidate-pool recall or Top5/10 coverage. The single Top1 gain is too small to establish a robust accuracy improvement; other metrics are mixed.

## Interpretation and next step

The earlier teacher-forced audit of the full epoch24 Stage 3 checkpoint found a small but positive net edge correction at high/mid noise (32 fixes/4 harms at t=300; 12/3 at t=100), while this generation screen shows that this edge-level benefit barely transfers to molecule-level Top-k accuracy at 20 draws. This supports the concern that evidence quality and how evidence enters the diffusion trajectory are separate bottlenecks. It does not prove the full fragment approach is invalid.

The matched predicted-fragment screen is complete: Base36 had 3/100 Top5/Top10 hits and the predicted Stage 3 arm had 2/100, losing input 68 and gaining none. See [`full_stage3_predicted_generation_screen_20261215.md`](full_stage3_predicted_generation_screen_20261215.md). This supports, but does not prove, that prediction/mapping noise erases some of the small gold-evidence effect. The gold arm itself did not increase Top5/10, so the projection-to-diffusion interface remains a second bottleneck. The next bounded screen trains only the existing per-edge trust gate for one epoch, then repeats the same paired generation protocol; Base36 and the full Stage 3 parent remain immutable.

## Reproduction and artifacts

- Runner: `experiment_records/run_full_stage3_oracle_generation_screen.sh`
- HPC output: `checkpoints/decoders/fragments/oracle300/full_stage3_gen100/`
- Summary JSON: `summary.json`; exact outputs, per-spectrum predictions, status files, checkpoint/input hashes, and summary hash are in the HPC directory's `manifest.txt`.
- Base36 SHA-256: `25150b8a3dd90bcd6a9c2e81e3690268403dec42249d0966181a0d5f7f5e41f9`
- Full Stage 3 epoch24 SHA-256: `ed9dbf64a5a4a21516e56b3fad776c5e45f6bcf8f16a243ca1f7acbdd57191d0`
- Gold screen summary SHA-256: `055b982a464a5e03f126137cd02395c371cbe6a561a0970b44d54d98beeaf782`
