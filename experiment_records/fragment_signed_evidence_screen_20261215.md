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

## Result and decision

The 3-epoch pilot completed successfully on two A800 GPUs. It resumed Stage 3 epoch24 at global step10848 and ended at epoch27, step12204. Each epoch covered 28,842 annotated training spectra in 452 batches/rank. The optimizer was freshly initialized. Mean training throughput was about 52 spectra/s; peak allocated memory was 27.4 GiB/GPU. The phase-end diagnostic changed only slightly: projection-presence precision/recall moved from 0.155/0.325 to 0.157/0.328, and projection-type accuracy from 0.808 to 0.809. These training diagnostics do not establish better downstream guidance.

The paired 100-spectrum validation screen completed with the same 20-candidate protocol:

| Metric | Base36 | Signed Stage 3 | Change |
|---|---:|---:|---:|
| Exact Top1 / Top5 / Top10 | 0 / 3 / 3 | 1 / 2 / 2 | +1 / -1 / -1 hits |
| Candidate-pool exact hits | 3/100 | 2/100 | -1 |
| Validity | 0.620 | 0.624 | +0.004 |
| Formula match | 0.3295 | 0.3425 | +0.0130 |
| Formula consistency | 0.519 | 0.547 | +0.028 |
| Tanimoto@10 | 0.3883 | 0.3698 | -0.0185 |
| Morgan Tanimoto@10 | 0.2664 | 0.2553 | -0.0111 |
| FGSim | 0.5770 | 0.5428 | -0.0342 |
| Inference time | 10.33 s | 14.97 s | +45% |

Paired cases explain the exact-match change: on input15 the correct candidate was already present in Base36 at zero-based candidate index1 (rank2), and signed evidence moved it to index0 (rank1); this is a reranking/generation-order gain, not a new pool hit. On input68 Base36 had the correct candidate at index0, while signed Stage 3 produced no exact candidate in its 20-item pool. The candidate pool therefore shrank from three hits to two, with one promotion offset by one lost molecule. This pilot **does not pass the predeclared gate** (improve Top5/Top10 without losing Base36 hits), so signed evidence remains opt-in and must not replace the Base36 default or trigger a longer training run. The small validity/formula gains are outweighed for the current objective by lower candidate recall, lower similarity metrics, and slower inference. A 100-spectrum screen is diagnostic, not a final benchmark.

## Implementation issue found during launch

The first launch failed before training because `map_to_parent` read `self.cfg` even though `FragmentRelationEncoder` did not store configuration. The failure produced no checkpoint; that partial output was removed after preserving the cause here. The fix passes `signed_evidence_enabled` into the encoder constructor and stores the boolean there. It was committed as `16bdf06`, pushed to `main`, and pulled on the server before the successful run. Legacy default remains false. The completed output manifest records training/inference exits, source hashes, and prediction hashes; `eval100/summary.json` SHA-256 is `9073e4fa2bbf90d30884bb48945c152159271c8169ab9efc1ff73960bd5e9576`.

Full outputs are retained in `checkpoints/decoders/fragments/signed/`: the epoch27 checkpoint and run config, both 100-spectrum prediction files, progress/resume state, paired summary, and manifest. No test-set evaluation or MCES computation was run.

## Follow-up: gold positive-only versus gold signed evidence

The predicted-evidence screen could confound the signed representation with errors in the predicted fragments. To isolate the effect of including negative labels at inference, the same full Stage 3 epoch24 checkpoint and the same first 100 validation annotations were run twice with oracle fragments: one arm projected only true local bonds; the other also projected annotated no-bond pairs. No weights were updated. This deliberately label-informed comparison is diagnostic only.

| Metric | Oracle positive-only | Oracle signed | Change |
|---|---:|---:|---:|
| Exact Top1 / Top5 / Top10 | 1 / 3 / 3 | 0 / 2 / 3 | -1 / -1 / 0 hits |
| Candidate-pool exact hits | 3/100 | 3/100 | 0 |
| Formula match | 0.3345 | 0.3415 | +0.0070 |
| Formula consistency | 0.529 | 0.557 | +0.028 |
| Tanimoto@10 | 0.3972 | 0.3972 | effectively unchanged |
| Morgan Tanimoto@10 | 0.2651 | 0.2693 | +0.0043 |
| FGSim | 0.5568 | 0.5734 | +0.0166 |

The 20-draw candidate pool remained at 3/100 in both arms. At Top10, annotated no-bond evidence replaced the positive-only hit on input68 with a hit on input32; at Top5 it lost inputs15 and68 and gained input32. This shows that true negative evidence changes the diffusion result, but did not increase candidate recall, and its ranking effects are mixed. The comparison uses a corrector trained on positive-only evidence, so it is not a fully trained signed model test.

## Follow-up: teacher-forced edge audit

The same epoch24 checkpoint was evaluated at noisy graph steps 300, 100, and 20 on 100 validation annotations. The only difference was whether gold projected edges included annotated no-bond pairs. Presence (bond/no-bond) and exact bond-class performance were measured separately; five-class precision/recall and confusion matrices are in `checkpoints/decoders/fragments/signed/edge100/summary.json`.

| Timestep | Evidence | Changed edges | Fixed | Harmed | Presence F1, base→guided | Bond-type accuracy on true bonds, base→guided |
|---:|---|---:|---:|---:|---:|---:|
| 300 | Positive-only | 14 | 10 | 2 | 0.37773→0.38089 | 0.25201→0.25437 |
| 300 | Signed | 19 | 10 | 7 | 0.37773→0.38024 | 0.25201→0.25437 |
| 100 | Positive-only | 4 | 4 | 0 | 0.93928→0.94001 | 0.91505→0.91647 |
| 100 | Signed | 5 | 4 | 1 | 0.93928→0.93979 | 0.91505→0.91647 |
| 20 | Positive-only | 1 | 0 | 1 | 0.99669→0.99645 | 0.99481→0.99434 |
| 20 | Signed | 1 | 0 | 1 | 0.99669→0.99645 | 0.99481→0.99434 |

The annotations projected an average of 15.4 positive and 102.7 no-bond pairs per spectrum. At the high-noise step, signed evidence made seven rather than two harmful edge changes while producing the same ten fixes; at the mid-noise step it added one harm and no extra fix. The bond-type accuracy among true bonds was unchanged between the two evidence modes. This points to the signed pathway's presence/absence influence as the current risk, rather than a measurable bond-type improvement. The positive-only branch has a better fix-to-harm balance in this audit.

These results do not justify extending the signed run or making signed evidence the default. The next change should focus on calibrating or limiting the negative-evidence contribution by reliability and denoising timestep, then repeat the same bounded edge audit before any molecule generation screen. Runner: `experiment_records/run_signed_oracle100.sh` for generation and `experiment_records/run_signed_edge_audit100.sh` for edge metrics. Both outputs and manifests are retained below `checkpoints/decoders/fragments/signed/`.
