# Base24 validation experiment registry

Last updated: 2026-11-20

This registry records completed validation runs so they can be reused without rerunning sampling. The full per-spectrum outputs, shard outputs, checkpoints, and original `run_config.yaml` files remain on the HPC server under the paths below. Immutable config snapshots are also stored in `checkpoints/experiment_registry/config_snapshots/`; the compact summaries here are an index, not a replacement for those files.

## Dataset and evaluation protocol

- Dataset: NIST20 validation split, 876 spectra.
- Seed: 42.
- Candidates generated per spectrum: 10.
- Final-step attempts per candidate: 1 for the three runs in this registry.
- Sampling: two shards; merged outputs are indexed by global spectrum index.
- Compare only runs with the same molecular graph/bond representation. The official Base24 run and the Kekulé runs use different representations and are not a controlled direct comparison.
- Validation references are used only after generation to calculate metrics.
- MCES is unavailable in these summaries when the solver times out; `null` must not be interpreted as zero.

## Runs

| Run | Training checkpoint | Sampling config | Full result | Shard outputs | Graph representation |
|---|---|---|---|---|---|
| Official Base24, full pretrained encoder | `checkpoints/experiment_nist20_third_cascade_base24_supervised12_gpu12/seed42/global_only/latest.pt` (epoch 24) | `.../seed42/global_only/run_config.yaml`; snapshot `experiment_registry/config_snapshots/base24_official_global_only.yaml` | `checkpoints/base24_fullencoder_validation_top10_seed42/validation_top10.json` | `validation_top10_shard0/1.json` and corresponding `.progress.jsonl` | Non-Kekulé (`kekulize_aromatic_bonds=false`) |
| Kekulé Base24 control | `checkpoints/base_kekule_scratch_seed42_12to24/seed42/global_only/latest.pt` | `.../seed42/global_only/run_config.yaml`; snapshot `experiment_registry/config_snapshots/base24_kekule_control_global_only.yaml` | `checkpoints/base_kekule_valenceproj_seed42_24/paired_validation/control/shard_aggregate_summary.json` | `val_top10_shard0/1.json` and progress files in `paired_validation/control/` | Kekulé (`kekulize_aromatic_bonds=true`) |
| Kekulé Base24 with differentiable valence projection | `checkpoints/base_kekule_valenceproj_seed42_24/seed42/global_only/latest.pt` (epoch 24) | `.../seed42/global_only/run_config.yaml`; snapshot `experiment_registry/config_snapshots/base24_kekule_projection_global_only.yaml` | `checkpoints/base_kekule_valenceproj_seed42_24/paired_validation/projected/validation_top10.json` | `validation_top10_shard0/1.json` and progress files in `paired_validation/projected/` | Kekulé; `base_valence_projection=true`, weight `0.1`, iterations `3` |

## Recorded metrics

Rates are fractions (multiply by 100 for percentages). These are validation results, not test-set results.

| Run | Validity | Formula match | Accuracy@1 | Accuracy@5 | Accuracy@10 | Morgan@1 | Morgan@5 | Morgan@10 | Tanimoto@10 | Formula consistency | Raw connected validity | Raw connected formula@5 | Inference sec/spectrum |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Official Base24, full pretrained encoder | 0.509475 | 0.176370 | 0.005708 | 0.013699 | 0.014840 | 0.133275 | 0.159739 | 0.160635 | 0.229889 | 0.171119 | 0.332078 | 0.474886 | 4.9951 |
| Kekulé Base24 control | 0.771461 | 0.233676 | 0.013699 | 0.023973 | 0.023973 | 0.154155 | 0.184590 | 0.184723 | 0.271180 | 0.226484 | 0.555594 | 0.599315 | 4.9645 |
| Kekulé Base24 with projection | 0.736986 | 0.239269 | 0.010274 | 0.025114 | 0.027397 | 0.152300 | 0.188235 | 0.190993 | 0.277767 | 0.232078 | 0.582763 | 0.619863 | 5.3693 |

The control summary is a compact aggregate of the two verified 438-spectrum shards; counts are summed and per-spectrum metrics are averaged. It is not a `src.sample` merged output, and global uniqueness was not recomputed. The original shard JSON/progress files remain authoritative. The aggregate JSON and original config snapshots are copied into this local `experiment_records/` directory as well as the HPC registry.

## Interpretation and comparison limits

- The official Base24 run and Kekulé runs are not directly comparable because aromatic-bond representation differs. Saved sampling signatures confirm `kekulize_aromatic_bonds=false` for official Base24 and `true` for the two Kekulé runs. Keep this distinction in any report.
- The Kekulé control and projection results differ by small, mixed amounts: projection validity is about 3.45 percentage points lower, Formula Match about 0.56 points higher, Accuracy@1 about 0.34 points lower, Accuracy@5 about 0.11 points higher, and Accuracy@10 about 0.34 points higher. The control is a 12-to-24 continuation while the projected model was trained as a fresh 24-epoch run, so this is exploratory evidence, not a clean causal ablation.
- `base_valence_projection` is an optional differentiable soft valence prior. The saved run config and checkpoint are needed to reproduce it; do not retrain solely to regenerate validation samples.

## Reusable encoder artifact

- Weights: `checkpoints/experiment_nist20_third_cascade_fullencoder_v4/encoder/best_encoder_weights.pt`
- Metadata: `checkpoints/experiment_nist20_third_cascade_fullencoder_v4/encoder/best_encoder_weights.json`
- Protocol: `full_train_encoder_v2`, best epoch 17, `test_used=false`.
- SHA-256: `f66b8a426654d66415b111b2e5e0bd1cb5b87c455220c6cc890d1b894566e3a`
- The official Base24 checkpoint already contains this exact encoder state (83 tensors; reported L2 difference 0), so swapping this encoder into Base24 and rerunning inference would duplicate existing work.

## Existing sampling-budget experiments (reuse; do not rerun)

### 32 final-step attempts versus 8

- 32-attempt runs: `checkpoints/fullmethod_finalattempts32_seed42_quick200/` (200 validation spectra, two 100-spectrum shards; 10 candidates/spectrum).
- 8-attempt paired control: `checkpoints/fullmethod_evidence_rerank_seed42_quick200/` (same 200 spectra and 10 candidates/spectrum).
- Primary artifacts: each directory's `validation_shard{0,1}.json`, progress JSONL, logs, and `candidate_ranking_diagnosis.json`.
- Paired exact-hit comparison: `checkpoints/fullmethod_finalattempts32_seed42_quick200/paired_vs_attempts8.json`.
- Mean shard metrics (each shard has 100 spectra):

| Final-step attempts | Validity | Formula match | Accuracy@1 | Accuracy@5 | Accuracy@10 | Morgan@10 | Tanimoto@10 | Inference sec/spectrum |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 0.5140 | 0.2260 | 0.000 | 0.015 | 0.015 | 0.1843 | 0.2840 | 6.6875 |
| 32 | 0.5530 | 0.2900 | 0.000 | 0.015 | 0.015 | 0.2034 | 0.3133 | 6.9171 |

Paired comparison reports identical hit sets: Top-1 0 vs 0, Top-5 3 vs 3, Top-10 3 vs 3; no gained/lost exact matches. On this small paired subset, more retries improved validity, formula match and similarity, but did not improve exact accuracy. This is not a full-validation or test-set result.

### 100 generated candidates per spectrum

- Protocol: `checkpoints/goal_accuracy_diagnostics_20261119/candidate_budget_100_n876/evaluation_protocol.json`.
- Run manifest (input split/hash, chunking, and per-GPU input assignments): `.../run_manifest.json`.
- Full validation: 876 spectra, 100 latent graph draws/spectrum, split into five sequential chunks of 20; seed 42; Full Method checkpoint `checkpoints/experiment_nist20_third_cascade_base24_supervised12_gpu12/seed42/cascade_supervised/latest.pt`; final-step attempts 8.
- Reuse outputs: `candidate_budget_curve_results.csv/.json`, `mist_validation_output_counts.json`, `mist_validation_counts_by_spectrum.json`, `control_5candidate_inchikey.json`, `candidate_pool_ranked_n64.json`, `candidate_budget_oracle_n64.json`, `candidate_ranking_diagnosis.json` if present, and the detailed analysis `candidate_count_fairness.md`.
- Native DiffMS-style raw valid-connected frequency ranking at 100 draws: Accuracy@1/5/10 = 1.37/3.54/4.79%; Morgan@1/5/10 = 0.1842/0.2635/0.2939.
- Formula-matched frequency ranking (disconnected candidates allowed as in the actual accepted pool): Accuracy@1/5/10 = 1.48/4.34/5.25%.
- Strict connected + formula-matched frequency ranking: Accuracy@1/5/10 = 1.60/4.57/5.48%; Morgan@1/5/10 = 0.1895/0.2643/0.2936; 16.66 unique candidates/spectrum on average and 97.49% coverage.
- Five-fold out-of-fold score/frequency fusion optimized for Top-10: Accuracy@1/5/10 = 1.48/4.91/5.82%, Morgan@10 = 0.2990. This validation estimate ties MSNovelist's 5.82% Accuracy@10; it does not improve Top-1 and is not a test-set win. The whole-validation fixed-alpha 5.94% result is a tuning result and must not be presented as unbiased.
- Candidate pool ceiling: strict formula+connected pool contains the reference InChIKey for 64/876 spectra (7.31% oracle Top-10 ceiling); OOF ranking captures 51 of these. Only 11/51 MSNovelist Top-10 hits are present in our pool; generation coverage and Top-1 ranking both need work.
- Fairness: report the method's generation budget (100 raw draws) separately from Top-k; native Top-10 is the primary quality comparison. Count-matched truncation is supplementary. The 100-draw result uses more inference compute than MIST beam decoding, so it is not runtime-matched.

## Reuse rules for future runs

1. Before sampling, check whether the matching `validation_top10.json` and both shard progress files already exist and are complete.
2. Reuse the saved `run_config.yaml`, checkpoint, seed, candidate budget, retry count, and split together. A changed setting means a new run directory and a distinct record.
3. Save each new run's manifest beside its outputs, including checkpoint and config SHA-256, code commit, dataset paths, GPU IDs, shard count, candidate budget, retry count, and merged metrics.
4. Do not rerun MCES if existing metrics suffice; retain timeout counts and `null` values explicitly.

