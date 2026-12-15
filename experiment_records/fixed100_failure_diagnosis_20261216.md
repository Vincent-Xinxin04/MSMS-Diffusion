# Fixed-100 candidate failure diagnosis (2026-12-16)

## Scope

This audit uses the completed seed-43 baseline arm from the paired 100-candidate inference screen. It covers 64 ordered NIST20 third-subset validation spectra, 100 candidates per spectrum, 32 terminal sampling attempts, and the fixed Stage-3 control checkpoint. The reference structure is used only for the post-generation audit. No model weights changed.

The incomplete 200-candidate run was stopped at the user's direction and is excluded. Its partial files remain separate.

## What fails

| Measure | Result |
| --- | ---: |
| Exact Top-1 / Top-5 / Top-10 | 0 / 3 / 5 of 64 |
| Exact candidate-pool coverage | 8 of 64 |
| Validity among 6,400 raw sampled structures | 62.19% |
| Formula match among raw sampled structures | 33.03% |
| Initially valid before terminal resampling | 55.53% |
| Initially formula-matching | 23.70% |
| Raw connected validity | 50.83% |
| Formula consistency in the ranked Top-10 metric | 95.00% |
| Distinct accepted ranked candidates | 1,549 total, 24.20 per spectrum on average |

The 95% formula-consistency figure concerns the ranked Top-10 output. It does not describe all raw samples. The sampler output deduplicates accepted candidates by InChIKey and pads unused ranks with empty entries. Thus 24.20 is the mean number of distinct accepted molecules available among the 100 output slots, not the raw-sample validity rate.

Final decode failures among the 6,400 raw samples were 2,012 Kekulé sanitization failures, 365 atom-valence failures, and 43 aromatic-nitrogen Kekulization failures. Most invalid raw structures therefore fail aromatic-system sanitization.

Among the 64 reference structures, the best Morgan radius-2 Tanimoto over the accepted ranked candidates was below 0.70 for 53 spectra. The mean of the per-spectrum best similarities was 0.406 and the median was 0.296. Eight spectra had an exact candidate. Two additional spectra had a candidate with a matching first InChIKey connectivity block but a different full InChIKey. These two require individual stereochemistry and standardization review before assigning the cause.

The paired greedy joint-fragment-mapping screen changed 66 of 6,400 candidate structures, yet preserved the exact-hit spectra and ranks exactly. It produced no gain at Top-1, Top-5, Top-10, or candidate-pool coverage. This confirms that the present edge-projection intervention is changing some bonds without making the whole molecular structure more accurate.

## Strategy under a fixed 100-candidate budget

1. Keep the candidate budget at 100 and keep the current fragment edge correction disabled for the next model comparison. Do not continue tuning its mapping or edge weights. Keep reranking deferred.
2. Stop broad hyperparameter sweeps. The measured error is structural. A useful change must improve exact whole-molecule outcomes, with validity and bond metrics treated as diagnostics.
3. Target the graph sampler and training representation. The first development branch should model chemically valid aromatic systems and valence-consistent bond sets jointly. The current independent categorical edge draws create many impossible aromatic subgraphs. Preserve the 100 candidate draws and compare against the frozen baseline on the same validation spectra and seed.
4. In parallel, design a training objective for complete molecular graphs. Align generated and reference graphs over equivalent atom permutations, and train on correlated graph errors rather than assuming that independent edge improvements imply an exact molecule. Any on-policy version must differ materially from the archived 100-step reverse-jump experiment, which regressed Top-1 and Top-5 against its matched control.
5. Promote a change only when a paired validation screen improves exact Top-1/5/10 without reducing exact candidate-pool coverage or causing material chemistry-quality regressions. Validity alone is insufficient.

The fixed-100 audit JSON is stored on the server at `checkpoints/decoders/fragments/stage2proj/03stage3/joint_mapping_ablation_100cand_20261215/fixed100_error_audit.json`. The reproducible local script is `experiment_records/analyze_fixed100_candidate_errors_20261216.py`.
