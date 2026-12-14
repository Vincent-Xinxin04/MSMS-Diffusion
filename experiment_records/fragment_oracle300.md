# Base36 versus gold-fragment oracle — validation diagnostic

## Question

Does the existing Stage 3 projection/corrector improve Base36 generation when the fragment prediction and mapping networks are bypassed and the corrector receives annotation-derived true local fragments and mappings?

## Paired protocol

- Split: first 300 spectra from the NIST20 third-subset validation inputs. The oracle annotation rows must match all 300 inputs by source spectrum ID, InChIKey, formula, and selected peak arrays; any mismatch aborts before inference.
- Base arm: `checkpoints/decoders/base36/checkpoint_epoch36.pt`, `global_only`.
- Oracle arm: `checkpoints/decoders/fragment_reliability/03_stage3_projection_rank_13ep/latest.pt`; this arm retains the trained Base36 and Stage 3 corrector but calls `encode_condition(skip_fragment_encoder=True)` and supplies gold evidence directly to every denoising step.
- Before inference, verify exact equality of `backbone.*`, `global_spectrum_encoder.*`, and edge marginals between the two checkpoints.
- Each spectrum gets 100 candidates, seed 42, common random numbers, 32 final-step attempts, connected-structure filtering, no formula repair, and bond-presence bias 0. MCES is skipped; the other metrics from the normal sample evaluator are retained.
- The two arms run concurrently on the two available GPUs. Outputs and per-spectrum progress are stored under the short path `checkpoints/decoders/fragments/oracle300/`; no `logs/` directory is created.

## Oracle projection and interpretation

Annotation atom indices follow the source molecule atom order, while sampling uses formula-inventory order. The diagnostic uses a deterministic element-preserving index permutation and verifies that the atom inventories match. It extracts true induced bond classes only for atom pairs inside valid, non-precursor annotated mappings of at most 32 atoms. Pairs outside those mappings receive no fragment evidence. Each positive mapped pair contributes at most once per peak; cross-peak support is counted separately. The exact annotated no-bond pair count is reported, but no negative evidence is injected because the current projection/corrector interface represents positive local-bond evidence only.

This deliberately leaks validation labels and provides an upper-bound diagnostic, not a valid benchmark score or deployable inference path. The result includes the normal generated-structure metrics and candidate-pool recall. A gain would show that high-quality evidence can help the existing corrector; it would not by itself establish that the learned fragment network can supply that evidence. No parameter selection or training is based on this diagnostic.

## Execution

Run with `experiment_records/run_fragment_oracle300.sh` after its code commit has been pulled to the server. The runner writes a manifest, arm status files, final metrics, and resumable per-spectrum output. The oracle run uses the validated validation annotation file; the Base36 arm receives no annotation mappings or graph labels.

## Completed result — 2026-12-15

Both arms exited successfully (`exit=0`). The Base36 arm completed at 2026-12-15 04:05:59 +08:00 and the oracle arm at 04:19:20 +08:00. They used GPUs 0 and 1 concurrently. Each generated 100 candidates for the same 300 validation spectra with seed 42 and common random numbers. The paired reference/annotation alignment check passed for all 300 inputs. MCES was skipped as specified.

| Metric | Base36 | Gold-fragment oracle | Change |
|---|---:|---:|---:|
| Exact Accuracy@1 | 0/300 | 1/300 | +1 |
| Exact Accuracy@5 | 13/300 | 13/300 | 0 |
| Exact Accuracy@10 | 17/300 | 15/300 | -2 |
| Exact candidate-pool oracle@100 | 23/300 | 25/300 | +2 |
| Validity | 0.6147 | 0.6250 | +0.0104 |
| Uniqueness | 0.9136 | 0.9099 | -0.0036 |
| All-candidate formula match | 0.3244 | 0.3371 | +0.0128 |
| Top-10 formula consistency | 0.9310 | 0.9347 | +0.0037 |
| Morgan Tanimoto@1 / @5 / @10 | 0.1824 / 0.2804 / 0.3070 | 0.1848 / 0.2789 / 0.3038 | mixed |
| FGSim | 0.6375 | 0.6348 | -0.0027 |
| MRR@10 | 0.0172 | 0.0183 | +0.0010 |
| Inference seconds per spectrum | 34.667 | 37.337 | +7.7% time |

Paired exact-hit transitions across the 300 spectra were: Top-1, 0 Base36-only versus 1 oracle-only; Top-5, 1 versus 1; Top-10, 3 versus 1. At candidate-pool level, 23 spectra were hits in both arms, none were lost by the oracle, and 2 additional spectra gained a correct candidate. The Top-1 structure changed on 177/300 spectra; mean Top-10 candidate-set Jaccard was 0.385. Thus the intervention is active and changes generations, but it adds little candidate recall and does not improve ranking consistently. The Top-10 loss is not evidence that gold labels themselves are harmful in general: this diagnostic injects only positive local bonds, uses the existing learned corrector, and does not encode annotated non-bond pairs as negative constraints.

### Interpretation and decision

This is a **diagnostic, not a benchmark result**: it deliberately uses validation labels and 300 spectra, so it must not be compared numerically with the 885-spectrum test scores or used to tune a final model. Important checkpoint caveat: `03_stage3_projection_rank_13ep/latest.pt` is a **one-epoch Stage-3 pilot** (cumulative epoch 13 from the Stage-2 checkpoint), not the fully trained 12-epoch Stage-3 checkpoint. The latter is `checkpoints/decoders/fragment_pipeline_20261214_stage2_stage3_diag/03_projection_corrector/latest.pt` (cumulative epoch 24; SHA-256 `ed9dbf64a5a4a21516e56b3fad776c5e45f6bcf8f16a243ca1f7acbdd57191d0`). Thus these generation results establish only that the one-epoch pilot failed to use gold positive-edge evidence consistently; they do not settle whether the fully trained corrector can. The oracle moved the candidate-pool ceiling from 23 to 25, while the ranked Top-5 stayed flat and Top-10 fell from 17 to 15. The evidence path is active (most Top-1 structures changed), and candidate generation has a small recall gain, but ranking did not improve consistently.

The one-epoch pilot result must not be generalized to the full Stage-3 model. Full-stage local bond-presence F1 remains about 0.21–0.27 and global projected-edge precision about 0.15, so predicted evidence quality is still weak. The full 12-epoch Stage-3 gold-evidence audit now shows consistent edge-level gains at t=300 and t=100. Preserve the Base36 default and all existing checkpoints; do not start stage 4 or reranking from edge-level evidence alone. The next gate is the paired molecule-level generation screen below.

### Artifact hashes

- Base36 result JSON: SHA-256 `55223315165869412d2154e2c76b9e5175c9ed7e65c1c51c1673cb308b37c3e7`.
- Oracle result JSON: SHA-256 `0343ab29bfdb2c64bb892cb40f64f87a4303e6bcf8cce9c35ae789796d7aaa90`.
- Server output directory: `checkpoints/decoders/fragments/oracle300/`.

## Teacher-forced oracle correction audit — 2026-12-15

To distinguish evidence quality from corrector behavior, the same Stage-3 checkpoint was audited on the same 300 annotated validation spectra. For each spectrum and each timestep, the same noisy parent graph was denoised once with the Base36 edge distribution and once with gold local positive-bond evidence; the reference labels were used only to score edge fixes and harms. The two shards used GPUs 0 and 1, seed 42, and timesteps 300/100/20. Both exited 0 and produced 900 per-spectrum/timestep records.

| Timestep | Changed pairs | Fixed / harmed | Wrong pairs, base → guided | NLL/pair, base → guided | Mean TV/pair | Support AUC |
|---:|---:|---:|---:|---:|---:|---:|
| 300 | 35 | 13 / 18 | 5,748 → 5,753 | 0.267519 → 0.267397 | 0.001010 | 0.8764 |
| 100 | 11 | 7 / 3 | 801 → 797 | 0.039105 → 0.038981 | 0.000437 | 0.8764 |
| 20 | 2 | 0 / 2 | 45 → 47 | 0.002988 → 0.002868 | 0.000113 | 0.8764 |

Per-spectrum bootstrap 95% intervals for net edge-fix rate include zero at all three timesteps: t=300 `[-0.000217, 0.000167]`, t=100 `[-0.000057, 0.000532]`, and t=20 `[-0.000035, 0]`. So the t=100 count is directionally positive but too small for a reliable gain. The **one-epoch pilot corrector** changes only 48 of 227,385 scored atom pairs across the three timesteps. Its probability updates are tiny, even with gold positive evidence; the full 12-epoch Stage-3 correction still needs the same audit before drawing a conclusion about learned correction capacity.

The oracle mappings covered on average 134.13 unordered parent pairs per spectrum: 16.01 gold positive-bond pairs and 118.12 known no-bond pairs. Positive evidence covered a mean 75.3% of reference bonds (median 95.1%) but the current oracle interface deliberately discards all mapped no-bond pairs. This identifies a concrete information-loss point: the projection/corrector receives positive support while most available local pair labels are omitted. The low edge-change count also shows a downstream correction-strength/learning limitation; simply improving the fragment predictor cannot fix that by itself.

### Decision

Do not extend the current Stage 3 recipe or start joint fine-tuning yet. Preserve the Base36 and current Stage-2/3 weights. First complete the 100-spectrum molecule-level screen with the fully trained Stage-3 corrector and gold evidence. If edge-level gains translate to candidate-pool and Top-k gains, prioritize Stage 2 evidence precision; if not, test a signed positive/negative projection before any longer training. No 885-test run is authorized by this diagnostic.

The audit implementation was added to `src.audit_fragment_correction` under `--oracle-evidence`; the durable two-GPU runner is `experiment_records/run_oracle_edge_audit.sh`. It was added in commit `bfcc635` and pulled to the server before execution. Summary JSON SHA-256: `8858fbe700e8d27be6bc714447db318743f8ea58543841c29b30599999b86807`; details are under `checkpoints/decoders/fragments/oracle300/edge_audit/`.

## Full Stage-3 gold-evidence edge audit — 2026-12-15

The full Stage-3 checkpoint (`epoch=24`, `global_step=10848`, SHA-256 `ed9dbf64a5a4a21516e56b3fad776c5e45f6bcf8f16a243ca1f7acbdd57191d0`) was audited on the same 300 spectra and noise draws. Before inference, exact tensor equality was confirmed for the Base36 backbone, global spectrum encoder, and edge marginals. Both GPU shards exited 0 and produced 900 records.

| Timestep | Changed pairs | Fixed / harmed | Wrong pairs, base → guided | NLL/pair, base → guided | Mean TV/pair |
|---:|---:|---:|---:|---:|---:|
| 300 | 41 | 32 / 4 | 5,748 → 5,720 | 0.267519 → 0.265916 | 0.000496 |
| 100 | 16 | 12 / 3 | 801 → 792 | 0.039105 → 0.038982 | 0.000221 |
| 20 | 1 | 0 / 1 | 45 → 46 | 0.002988 → 0.002910 | 0.000053 |

Paired per-spectrum bootstrap 95% intervals for the net edge-fix rate were t=300 `[0.000256, 0.000849]`, t=100 `[0.000050, 0.000664]`, and t=20 `[-0.000023, 0]`. With the fully trained corrector, gold positive evidence produces a consistent edge-level gain at high and middle noise; this is substantially stronger than the one-epoch pilot. The correction still changes very few atom pairs, and low-noise argmax errors do not improve. Edge-level gains are promising, but they do not prove higher molecular Top-k accuracy.

### Next gate: molecule-level paired screen

Run 100 fixed validation spectra with 20 candidates per spectrum, seed 42, common random numbers, connected filtering, and 32 final-step attempts. Compare the immutable Base36 checkpoint against the **fully trained** Stage-3 checkpoint supplied gold mappings/local graphs. This is a fast screening budget, not a replacement for the locked 100-candidate evaluation. Report paired Top-1/5/10, candidate-pool exact hits, and all inexpensive unified metrics; MCES remains skipped. If the oracle arm improves candidate-pool recall and ranked exact hits, focus the next Stage-2 experiment on raising predicted evidence quality. If teacher-forced edges improve but molecule-level metrics do not, focus Stage 3 on propagating local corrections through reverse sampling without harming Base36-correct structure decisions. The runner is `experiment_records/run_full_stage3_oracle_generation_screen.sh`; it preserves all earlier outputs and writes to `checkpoints/decoders/fragments/oracle300/full_stage3_gen100/`.
