# Full Stage 3 predicted-fragment generation screen (2026-12-15)

## Question and protocol

This paired screen tests whether the learned Stage 2/3 fragment branch helps when it predicts its own local graphs and mappings. It uses the same first 100 ordered validation spectra as the full-Stage-3 gold-fragment screen: 20 candidates per spectrum, seed 42, common random numbers, 32 final-step attempts, connected filtering, no formula-guided repair, bond-presence bias 0, and MCES skipped. Base36 and the fully trained cumulative-epoch-24 Stage 3 checkpoint ran concurrently on two GPUs. Exact accuracy is InChIKey-based; validation labels are used only by the scorer after generation.

## Results

| Metric | Base36 | Stage 3, predicted fragments |
|---|---:|---:|
| Top1 exact hits | 0/100 | 0/100 |
| Top5 exact hits | 3/100 | 2/100 |
| Top10 exact hits | 3/100 | 2/100 |
| Candidate-pool spectra containing exact truth (20 draws) | 3/100 | 2/100 |
| Validity | 0.620 | 0.616 |
| Formula match | 0.3295 | 0.3375 |
| Formula consistency | 0.519 | 0.544 |
| Tanimoto@10 | 0.3883 | 0.3684 |
| Morgan Tanimoto@10 | 0.2664 | 0.2538 |
| FGSim | 0.5770 | 0.5378 |
| MRR@10 | 0.0133 | 0.0083 |

The paired Top5/Top10 hit at input index 68 is present under Base36 and lost under predicted Stage 3; no new exact hits were gained. Similarity metrics and ranking score also regress in this small screen, while formula-match and formula-consistency rise slightly. These results are directional only (100 spectra, 20 draws), not evidence of a benchmark-sized loss.

Together with the gold-fragment screen (3/100 Top5 and Top10, unchanged from Base36), this supports the hypothesis that predicted fragment/mapping noise cancels the limited edge-level benefit seen under true evidence. It does not establish that prediction noise is the only cause: the gold screen itself did not improve Top5/10, so the correction-to-trajectory interface is also a bottleneck.

## Next experiment

Run a bounded trust-gate calibration pilot on the fully trained Stage 3 checkpoint. Enable the already implemented per-edge trust gate, train only its parameters for one additional epoch on the training split, then repeat the same 100-spectrum/20-candidate paired validation screen. Keep Base36, Stage 2, Stage 3 parent, and all original outputs immutable. Extend gate training only if this pilot improves paired exact hits without worsening the edge-level no-harm diagnostics.

## Reproduction and artifacts

- Runner: `experiment_records/run_full_stage3_predicted_generation_screen.sh`
- HPC output: `checkpoints/decoders/fragments/diag/pred100/`
- Summary: `summary.json`; manifests, per-spectrum outputs, status files and hashes are in the same directory.
- Base36 SHA-256: `25150b8a3dd90bcd6a9c2e81e3690268403dec42249d0966181a0d5f7f5e41f9`
- Full Stage 3 SHA-256: `ed9dbf64a5a4a21516e56b3fad776c5e45f6bcf8f16a243ca1f7acbdd57191d0`
- Predicted-screen summary SHA-256: `7d95cfeea612fa3e7c8ba602e86a1646c7428edfa1f4b65aa5c3fcb3521f6fc9`
