# Signed fragment evidence screen (2026-12-15)

## Motivation from controlled screens

Three matched 100-spectrum validation screens used seed 42, 20 candidates/spectrum, 32 final-step attempts, common random numbers, connected filtering, and no formula repair or bond bias:

| Arm | Top1 / Top5 / Top10 | Candidate-pool exact hits | Key paired result |
|---|---:|---:|---|
| Base36 | 0 / 3 / 3 | 3 | Reference for these screens |
| Fully trained Stage 3 + gold positive bonds | 1 / 3 / 3 | 3 | One Top1 gain; no Top5/10 or pool gain |
| Fully trained Stage 3 + predicted fragments | 0 / 2 / 2 | 2 | Lost Base36-only input 68; no gain |
| One-epoch Stage 3 trust-gate-only pilot | 1 / 2 / 2 | 2 | Gained Top1 input 15, but lost input 68 at Top5/10; details in [`stage3_trust_gate_pilot_20261215.md`](stage3_trust_gate_pilot_20261215.md) |

The gold and predicted arms show that correct local evidence has some edge-level value, while the predicted branch can lose a Base36 hit. The one-epoch trust gate did not recover that loss. These small screens do not establish stable candidate-accuracy changes, but they justify inspecting the representation passed to the corrector.

## Code finding

The local bond head predicts a five-class distribution including no-bond, and Stage 2 trains a separate no-bond/bond-presence loss. Before this change, `FragmentRelationEncoder.map_to_parent` projected only `local_edge_prob[..., 1:]`; it discarded the no-bond class. The gold-oracle helper did the same. The corrector therefore received positive bond proposals and support, but no explicit signal that a mapped local pair was predicted or known to be unbonded. This is a concrete information-loss point consistent with false positive edge guidance.

## Change under screen

An opt-in `model.signed_fragment_evidence_enabled` path now projects both positive bond-class mass and no-bond mass. Positive `edge_support` remains separate for the existing projection-presence loss and diagnostics; `edge_negative_support` and `edge_total_support` carry absence and total mapped-pair evidence. The corrector receives normalized five-class evidence and a signed support feature `log1p(positive)-log1p(no_bond)`, and its continuous evidence gate uses total mapped-pair mass. The legacy behavior remains the default (`false`) until the screen passes. Oracle inference includes negative labels only when this option is enabled.

This preserves the Base36 backbone, encoder, Stage 2 fragment predictor, model width, candidate budget, and overall pipeline. The signed Stage-3 treatment is initialized from the full epoch24 Stage-3 checkpoint and continued for three epochs with a fresh optimizer. Only training-split annotations are used for learning; validation is used only for the bounded paired screen.

## Pilot protocol and decision gate

- Parent: full Stage 3 epoch24, SHA-256 `ed9dbf64a5a4a21516e56b3fad776c5e45f6bcf8f16a243ca1f7acbdd57191d0`; Base36 SHA-256 `25150b8a3dd90bcd6a9c2e81e3690268403dec42249d0966181a0d5f7f5e41f9`.
- Train only the Stage 3 projection/correction phase for three added epochs (cumulative epoch27), seed42, two GPUs, batch32/GPU, fresh optimizer. No validation selection and no test use.
- Compare Base36 against signed Stage 3 on the first 100 validation spectra, 20 candidates each, seed42/common random numbers, up to 32 final-step attempts, connected filtering, formula repair off, bond bias0. Skip MCES.
- Advance to longer training only if the pilot has a positive paired Top5/Top10 gain without losing existing Base36 hits, and edge-level validation does not show increased false corrections. Otherwise keep the feature opt-in and retain all results as a rejected screen.

## Artifacts

- Runner: `experiment_records/run_signed_fragment_evidence_screen.sh`
- Expected HPC output: `checkpoints/decoders/fragments/signed/` with `train/`, `eval100/`, manifest, predictions, paired summary, and hashes.
- The earlier Base36/oracle/predicted screens and the trust-gate pilot remain preserved under `checkpoints/decoders/fragments/oracle300/` and `checkpoints/decoders/fragments/diag/`.
