# Stage 2 projected-edge supervision screen results (2026-12-15)

## Executive result

The treatment directly supervised projected parent-edge presence and type in
Stage 2. It improved projected-edge recall and bond-type accuracy in the
100-spectrum diagnostic, while projected precision and mapping localization
slightly regressed. A matched 80-update Stage-3 continuation and 100-spectrum
generation screen then showed no Top-5/Top-10 or candidate-pool difference
between treatment and control. The intervention did not produce a reliable
molecule-level accuracy gain, so this short run does not justify expanding it
to full training.

## Stage-2 evidence audit

All three rows below use the same first 100 validation annotations. `source`
is the saved Stage-2 epoch-12 checkpoint before the added epoch. `control` and
`treatment` each received one additional matched epoch. Only treatment enabled
the direct projected-edge supervision loss.

| Audit measure | Source epoch 12 | Control | Projected supervision |
|---|---:|---:|---:|
| Projected global precision | 0.149 | 0.148 | 0.147 |
| Projected global recall | 0.525 | 0.539 | 0.667 |
| Projected global F1 | 0.232 | 0.232 | 0.240 |
| Annotation-covered precision | 0.179 | 0.180 | 0.178 |
| Annotation-covered recall | 0.574 | 0.586 | 0.710 |
| Annotation-covered F1 | 0.273 | 0.275 | 0.284 |
| Annotation-covered bond-type accuracy | 0.504 | 0.514 | 0.647 |
| Local-bond precision, true atom set | 0.288 | 0.286 | 0.243 |
| Local-bond recall, true atom set | 0.166 | 0.204 | 0.335 |
| Local-bond F1, true atom set | 0.211 | 0.238 | 0.282 |
| Mapping Top-1 | 0.438 | 0.437 | 0.433 |
| Mapping Top-4 | 0.879 | 0.885 | 0.872 |
| Unmatched mapping fraction | 0.274 | 0.284 | 0.303 |

The added loss drove recall and type accuracy up, but did not improve projected
precision. Local bond precision and mapping localization declined. This is a
precision/recall tradeoff, not a clean improvement in fragment evidence
quality.

## Matched Stage-3 screen and generation

Control and treatment each received the same 80 Stage-3 updates from their
respective Stage-2 checkpoints. Base36, Stage-3 control, and Stage-3 treatment
then generated 20 candidates for each of the first 100 validation spectra with
seed 42, common random numbers, connected-structure filtering, and no formula
repair. References were used only for scoring. All three prediction files
contain 2,000 candidates and all arms used the same recorded protocol.

| Metric | Base36 | Stage-3 control | Projected-supervision treatment |
|---|---:|---:|---:|
| Top-1 exact hits | 0/100 | 1/100 | 1/100 |
| Top-5 exact hits | 3/100 | 3/100 | 3/100 |
| Top-10 exact hits | 3/100 | 3/100 | 3/100 |
| Candidate-pool exact hits | 3/100 | 3/100 | 3/100 |
| Validity | 0.6200 | 0.6235 | 0.6255 |
| Formula match | 0.3295 | 0.3380 | 0.3380 |
| Tanimoto@10 | 0.3883 | 0.3842 | 0.3897 |
| Morgan Tanimoto@10 | 0.2664 | 0.2632 | 0.2653 |
| FGSim | 0.5770 | 0.5674 | 0.5790 |
| MRR@10 | 0.0133 | 0.0183 | 0.0183 |

Paired Top-5, Top-10, and candidate-pool hit sets were identical between the
Stage-3 arms. Both retained Base36's input-68 hit at rank 2 and had a Top-1
gain on input 15. The Stage-3 treatment did not gain any exact hits over its
matched control. Similarity and validity measures were mixed and close.

The paired teacher-forced correction audit also found no decision-count
difference between Stage-3 control and treatment. At t=300 both had 4 fixes and
1 harm, at t=100 both had 1 fix and 1 harm, and at t=20 both had no changes.
Paired guided-NLL differences were on the order of 1e-6 and did not favor the
treatment.

## Interpretation and next step

Direct projected supervision taught the fragment branch to call more edges
bonds, including more true bonds, but the additional positives did not improve
exact candidate coverage and came with lower local precision and weaker
mapping localization. The Stage-3 correction interface made almost identical
edge decisions across arms. The evidence points to candidate-generation
trajectory sensitivity and fragment precision as remaining bottlenecks.

Do not extend this exact training recipe. Keep the original Base36 and parent
checkpoints immutable. Any next fragment experiment should target better
positive-edge precision or an on-policy correction objective, then pass a
small paired generation screen before broader compute is committed.

## Whole-molecule bond-error budget

To test whether exact-molecule failures were usually one bad bond or larger
structural divergences, all 20 ranked candidate slots for the same 100 spectra
were compared with their references using a stereochemistry-blind maximum
common substructure with element and bond-order matching. The reference was
used only for this post-generation diagnostic. This is an approximate
substructure measure, not an exact graph-edit distance and not a deployable
ranking score.

| Arm | Top-1 mean reference-bond recall | Best of 20 mean reference-bond recall | Best of 20 mean bond F1 | Best-of-20 median MCS-induced bond edits | Inputs with best-of-20 bond F1 ≥ 0.90 | Inputs with best-of-20 bond F1 < 0.50 |
|---|---:|---:|---:|---:|---:|---:|
| Base36 | 0.543 | 0.677 | 0.675 | 12 | 11 | 21 |
| Stage-3 control | 0.530 | 0.666 | 0.664 | 12 | 11 | 25 |
| Projected-supervision treatment | 0.529 | 0.663 | 0.659 | 12 | 11 | 25 |

Across these candidate pools, most exact misses were not near-complete graphs
with a single wrong edge. Even the best candidate among 20 had a median of 12
MCS-induced bond edits, and only 11/100 spectra in each arm had a candidate
whose bond F1 reached 0.90. Base36 had slightly better whole-graph overlap than
either Stage-3 arm. Thus the user's accumulation concern is supported, while
the observed error pattern also points to broad structural divergence in many
spectra. Improving one local edge is unlikely to recover those cases by
itself.

One additional spectrum, input 8, had an exact bond-connectivity candidate in
the top 20 under all three arms but did not have an exact isomeric InChIKey
match. This isolates a stereochemistry-only mismatch for that candidate. It
is a separate issue from the broader bond-graph errors.

The audit timed out on 15–17 of 6,000 pairwise MCS comparisons per arm. Its
summary is at
`checkpoints/decoders/fragments/stage2proj/03stage3/molecular_error_budget/summary.json`.
Input predictions and checkpoints were unchanged.

## Reproduction and artifacts

- Training and teacher-forced audit runner
  `experiment_records/run_stage2proj_stage3_screen.sh`
- Paired generation/evidence summary script
  `experiment_records/summarize_stage2proj_screen_20261215.py`
- Remote outputs
  `checkpoints/decoders/fragments/stage2proj/` and
  `checkpoints/decoders/fragment_reliability/04_diagnostics/`
- The `paired_summary.json` for the three-arm generation screen has SHA-256
  `2430750a8d8a61433741e723c53d9329610ff1df08cf3e02d8c01567334295e4`.
- Stage-3 screen status records `screen_complete`; no experiment process is
  currently running.
