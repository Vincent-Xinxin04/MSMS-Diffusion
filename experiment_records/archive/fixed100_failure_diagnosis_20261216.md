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

The paired greedy joint-fragment-mapping screen kept the exact-hit spectra and first exact ranks unchanged. The earlier count of 66/6,400 refers to different SMILES occupying the same ranked output row, which includes rank-order changes. Aligning by raw candidate_index in the saved progress files shows 10/6,400 sampled structures with different decoded SMILES. Four had a different accepted output. Three baseline candidates were rejected because of formula inconsistency and became accepted in the joint-mapping arm. One accepted molecule changed to another accepted molecule. None was an exact match. Candidate-pool coverage and Top-1/5/10 were unchanged. This intervention therefore did not improve whole-molecule recall.

Post-hoc candidate review identified the eight unchanged pool-hit spectra and first exact ranks as follows. Spectrum IDs 535871, 9172, 751856, 510854, 190072, 449986, 727064, and 680093 had first exact ranks 13, 4, 16, 7, 11, 7, 5, and 5. Six of these were included in the trace replay. Spectrum 390143 had a rank-1 candidate with the same InChIKey connectivity block but a different full key. Four additional high-similarity misses were traced at spectrum IDs 633193, 490916, 25736, and 376478. Their best Morgan similarities were 0.657, 0.571, 0.642, and 0.733, respectively. These remain diagnostic near misses, not exact hits.

The paired reverse-chain trace has completed for these 11 spectra in both arms. Every selected raw candidate replayed to the saved structure, and six reverse time points were recorded per candidate. Full local-fragment, mapping, projected-edge, and correction records are on the server at checkpoints/decoders/fragments/stage2proj/03stage3/joint_mapping_ablation_100cand_20261215/fragment_traces_20261216/. Per-edge causal interpretation is pending review of those JSON files.

## Strategy under a fixed 100-candidate budget

1. Keep the candidate budget at 100 and keep the current fragment edge correction disabled for the next model comparison. Do not continue tuning its mapping or edge weights. Keep reranking deferred.
2. Stop broad hyperparameter sweeps. The measured error is structural. A useful change must improve exact whole-molecule outcomes, with validity and bond metrics treated as diagnostics.
3. Target the graph sampler and training representation. The first development branch should model chemically valid aromatic systems and valence-consistent bond sets jointly. The current independent categorical edge draws create many impossible aromatic subgraphs. Preserve the 100 candidate draws and compare against the frozen baseline on the same validation spectra and seed.
4. In parallel, design a training objective for complete molecular graphs. Align generated and reference graphs over equivalent atom permutations, and train on correlated graph errors rather than assuming that independent edge improvements imply an exact molecule. Any on-policy version must differ materially from the archived 100-step reverse-jump experiment, which regressed Top-1 and Top-5 against its matched control.
5. Promote a change only when a paired validation screen improves exact Top-1/5/10 without reducing exact candidate-pool coverage or causing material chemistry-quality regressions. Validity alone is insufficient.

The fixed-100 audit JSON is stored on the server at `checkpoints/decoders/fragments/stage2proj/03stage3/joint_mapping_ablation_100cand_20261215/fixed100_error_audit.json`. The reproducible local script is `experiment_records/analyze_fixed100_candidate_errors_20261216.py`.
