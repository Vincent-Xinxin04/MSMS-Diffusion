# Experiment records

**Current optimization ledger (2026-12-09):** [`optimization_ledger_20261209.md`](optimization_ledger_20261209.md) consolidates the Base36/fragment/ranker results, records the latest gate and RRF protocols, compares them with FRIGID-FT, and lays out the next targeted training experiment. The next experiment is a plan only; no job was started while writing this ledger.

This directory is the lightweight, version-controlled index for reusable experiment artifacts. Large checkpoints and full per-spectrum outputs stay on the HPC server; the records here preserve their paths, hashes, configs, protocols, and headline results so completed work is not repeated.

## Current Base36 comparison, unified 885-spectrum test scorer

### Current fragment evidence diagnosis (2026-12-15)

The fully trained Stage 3 model with annotation-derived gold fragments was paired against Base36 on the first 100 validation spectra (20 candidates each, seed 42, two GPUs). Top1 was 0/100→1/100, but Top5/Top10 and candidate-pool exact coverage stayed 3/100. In the matched predicted-fragment screen, Base36 had 3/100 Top5/Top10 hits and Stage 3 had 2/100, losing one Base36-only hit and gaining none. A one-epoch trust-gate-only pilot also ended at 2/100 Top5/Top10, so it was not extended. Code inspection found that the local no-bond class was discarded during parent projection; a three-epoch signed-evidence pilot then remained below Base36 at Top5/10 (2/100 vs 3/100) and lost one candidate-pool hit. A paired gold positive-only versus gold signed screen held the candidate pool at 3/100 but reduced Top1/Top5 (1/3/3→0/2/3); teacher-forced edge audit showed more harmful changes from signed evidence at high noise without extra fixes. Signed evidence remains opt-in and the longer run was rejected. See [`full_stage3_gold_generation_screen_20261215.md`](full_stage3_gold_generation_screen_20261215.md), [`full_stage3_predicted_generation_screen_20261215.md`](full_stage3_predicted_generation_screen_20261215.md), [`stage3_trust_gate_pilot_20261215.md`](stage3_trust_gate_pilot_20261215.md), [`fragment_signed_evidence_screen_20261215.md`](fragment_signed_evidence_screen_20261215.md), and HPC outputs under `checkpoints/decoders/fragments/`.

**Current default checkpoint:** Base36 epoch36 rebuild, 17/49/66 hits. The historical 21/52/67 checkpoint was deleted; its result remains a historical comparator, not the current model. The current epoch36 decoder checkpoint is at `checkpoints/decoders/base36/checkpoint_epoch36.pt` (SHA-256 `25150b8a3dd90bcd6a9c2e81e3690268403dec42249d0966181a0d5f7f5e41f9`). The phase checkpoints that previously accompanied it were removed during the 2026-12-13 cleanup by mistake; only their recorded hashes and training details remain. No copy was found in the checked server project, user recycle area, or accessible snapshot paths. See [`checkpoint_directory_cleanup_20261213.md`](checkpoint_directory_cleanup_20261213.md) for the correction and remaining files.

| Model | Status | Top-1/5/10 hits (885) |
| --- | --- | ---: |
| **Base36 current default** | Rebuilt, epoch 36 | **17/49/66** |
| Base36 historical best | Deleted weights; result retained | 21/52/67 |
| MIST+Neuraldecipher | Existing baseline predictions | 29/42/49 |
| MIST+MSNovelist | Existing baseline predictions | 25/50/53 |
| MIST+MolForge | Existing baseline predictions | 6/23/27 |
| DiffMS-FT | Project-finetuned; 522 unsupported inputs counted as misses | 7/21/28 |
| FRIGID-FT | Project-finetuned; 499 unsupported inputs counted as misses | 85/107/119 |

The locked all-model output is HPC `checkpoints/archive/baseline_comparison/metrics/all_models_metrics.json` (SHA-256 `5a09f29493f0b90ca623525213691755087b37acb8e9345aeedfba8fc58396e3`) with summary `all_models_summary.csv`. MCES solver limits differ between the earlier MIST scorecard and later project runs, so compare MCES only where the timeout protocol matches. The 17/49/66 model's own final output and metrics are also recorded in `base36_rebuild_batch512_20261129.md`.

The tracked defaults describe the **final Base36 joint phase**: seed 42, global-only graph diffusion, gated peak cross-attention enabled, encoder unfrozen, decoder/encoder LR `2e-5`/`2e-6`, BF16, 2 GPUs × batch 16 (effective batch 32), 100 candidates, 32 final-step attempts, connected filtering, formula repair off, and bond bias 0. The recorded full 24→30→32→36 schedule and per-phase settings remain in the manifests and `base36_rebuild_batch512_20261129.md`; the original server-side phase checkpoint files and some resolved YAMLs are no longer present. The 2026-11-21 best-chain manifest identifies its source commit and stage checkpoint hashes.

`base36_annotation_pairs_training_plan.json` and `base36_annotation_pairs_v2_run.json` are historical records, not runnable jobs: they referenced the deleted 21/52/67 checkpoint. Their status now records that the source is unavailable and that no matching run artifact/process is present. Any new fragment run must be rebound to the immutable current Base36 SHA and receive a new run manifest.

### Historical-best scorecard (2026-11-25; not the current checkpoint)

The preserved final top-10 predictions were scored by `baseline/src/reproduction/evaluate_predictions.py`. MCES uses an 11-second solver limit; lower is better. Other metric columns are in `unified_main_comparison_mces_20261125.json` and the full server `summary.csv`. Our methods generated 100 candidates with up to 32 final-step attempts before final ranking; MIST baselines supplied stored top-10 predictions. This budget difference is part of each method's protocol.

| Model | Top-1/5/10 hits | MCES@1 | MCES@5 | MCES@10 |
| --- | ---: | ---: | ---: | ---: |
| Base36 historical best | 21/52/67 | 12.5757 | 10.7819 | 10.1446 |
| Cascade | 25/52/67 | 12.1367 | 10.5073 | 9.9000 |
| Support | 22/55/70 | 12.3113 | 10.4802 | 9.8520 |
| ProjectionV4 | 24/52/67 | 12.3045 | 10.6667 | 10.0017 |
| MIST+Neuraldecipher | 29/42/49 | 29.8452 | 29.2062 | 29.0169 |
| MIST+MSNovelist | 25/50/53 | 38.7944 | 38.6017 | 38.5791 |
| MIST+MolForge | 6/23/27 | 33.9085 | 33.1644 | 33.0345 |

The historical Cascade 25/52/67 row is a rescoring of saved candidates generated before the projection-endpoint bug fix. Its training checkpoint is unavailable, so it is a historical target rather than a reproducible current control. Current fragment checkpoints and same-path comparisons are tracked in `optimization_ledger_20261209.md`.

The previously scored non-MCES columns matched exactly after MCES was added. These historical project variants do not beat Neuraldecipher on Top-1. The test split has already been used for iteration, so these numbers are internal comparisons rather than an untouched holdout result.

## Existing completed records

- `fragment_oracle300.md`: oracle evidence diagnostics. The first paired generation used a one-epoch Stage-3 pilot and did not improve Top-5/10; it does not characterize the full Stage-3 model. A teacher-forced audit of the fully trained Stage-3 checkpoint then showed positive net edge fixes at t=300/100. A paired molecule-level screen is the next gate. All oracle runs intentionally leak validation labels and are diagnostics, not benchmark scores.
- `fragment_pipeline_stage2_stage3_20261214_results.md`, `fragment_opt_screen_20261214.md`, and `fragment_bond_reliability_20261214.md`: staged Stage-2/3 training, controlled one-epoch follow-up screens, and evidence-quality audits. Together they show low local/projected edge precision, no proven end-to-end gain over Base36, and insufficient candidate-pool recall to beat FRIGID through reranking alone.
- `base36_fragment_capacity_mapping_screen_20261212.json`: completed paired 64-spectrum validation screen for capacity-constrained fragment mapping. Top1/5/10 tied the saved independent-mapping control (1/3/6); no gained or lost spectra. The pre-registered gate failed, so the method was stopped without a full-validation or test run; all outputs and metrics remain on HPC.

- `graph_conditioned_trust_20261124.json`: paired 200-spectrum validation screen; no exact-hit gain, lower similarity and validity, so the optional gate was removed from main.
- `local_fragment_nodes_screen_20261124.json`: paired validation screen; no hit gain, so the optional node/activity losses were removed from main.
- `fragment_graph_adapter_20261124.json`: architecture smoke test only; the unproven optional adapter was removed from main. No accuracy claim.
- `stereo_representation_audit_20261124.json`: full-InChIKey stereo limitation in saved NIST20 third-subset candidates.

- `base24_validation_registry.md` / `.json`: Base24, Kekulé representation, differentiable valence projection, encoder reuse, and paired validation results.
- `candidate_budget_100_run_manifest.json`: exact spectrum/chunk assignment and input hash for the 100-draw validation run.
- `candidate_ranking_offline_audit.md`: cached 100-draw pool ranking results, OOF fragment-evidence reranking, and the score-calibration caveat for multi-chunk sampling.
- `bond_weight_ablation_run_manifest.json`: matched 24-to-28 continuation with bond-positive weight 1.0 vs 1.5, paired InChIKey hits, candidate-pool diagnosis, checkpoints, configs, and artifact hashes.
- `highnoise_t250_w125_run_manifest.json`: epoch-32 high-noise weight-1.25 run with saved 200-spectrum validation and full 885-spectrum test outputs. The manifest records the control/treatment batch-size mismatch (16 vs 8 per GPU), so this is exploratory and does not isolate the loss-weight effect.
- `highnoise_matched_base24to28_run_manifest.json`: matched Base24→28 high-noise weight 1.0 vs 1.25 experiment. Both arms and the paired 200-spectrum validation screen completed. The 1.25 arm tied exact accuracy, reduced Top-5/10 structural similarity, and had no exact-match oracle gain; do not expand to full validation. The manifest records exact configs, checkpoint/result hashes, paired outcomes, and bootstrap intervals.
- `base24_spectrum_condition_intervention_manifest.json`: Base24-only paired test of normal, zeroed, and same-formula donor spectra on 57 validation spectra. The model uses the full-trained encoder. Same-noise edge NLL responds to the correct spectrum, but the small generated-candidate comparison is noisy and shows a possible conditioning/sampling mismatch; do not remove spectral conditioning based on this screen.
- `base24_architecture_bottleneck_audit.md`: code-level audit of pooled Base conditioning, the diffusion loss, bond-count diagnostics, and a matched Base24 continuation plan for training with differentiable valence projection.
- `base24_valence_projection_matched_plan.json`: paired Base24→28 continuation protocol, with source/config/data hashes and fixed validation subset definition.
- `base24_valence_projection_run_manifest.json`: completed matched Base24→28 control vs differentiable valence-projection screen, with checkpoint hashes, validation losses, paired InChIKey/similarity results, bootstrap intervals, and artifacts. Projection improved validity but not exact accuracy or overall similarity; do not expand to full validation.
- `nist20_test_top10_comparison_manifest.json`: completed 885-spectrum NIST20 test comparison, saved candidate paths, sampling protocol, full-InChIKey accuracy recomputation, structural metrics, and baseline table. The actual model output used epoch-12 `latest.pt`, not epoch-10 `best.pt`.
- `base24_non_kekule_projection_seed42_test100_manifest.json`: completed Base24 global-only training and 100-candidate / 32-final-attempt NIST20 test evaluation, including exact config, data/checkpoint/output hashes, MIST comparison, and an evaluation-timeout caveat.
- `base24_best36_low_lr_continuation_seed42_manifest.json`: complete no-validation continuation from the preferred gated per-peak epoch-36 checkpoint to epoch 42. Candidate generation covered all 885 test spectra at 100 candidates / 32 attempts; epoch 42 gained 2 Top-5 hits but lost 3 Top-10 hits against epoch 36, so epoch 36 remains preferred.
- `base24_best36_require_connected_seed42_manifest.json`: complete 885-spectrum inference with the existing `--require-connected` constraint, holding epoch36 weights, seed, 100 candidates, and 32 attempts fixed. Accuracy improves by 1/6/2 Top-1/5/10 hits; Top-5/10 edge MIST+MSNovelist, while Top-1 remains lower. Formula consistency declines, and MCES is unavailable.
- `base24_best36_connected_bias01_seed42_manifest.json`: same epoch36 checkpoint and complete test protocol with connectivity filtering plus a final-step bond-presence logit bias of 0.1. It ties Top-1 and adds 2/1 Top-5/10 hits over connectivity alone; similarity and validity metrics dip slightly. Keep as an experimental option for later selection; the bias is not enabled by default.
- `base24_epoch36_connected_bias01_unfreeze32_seed42_manifest.json`: tests bias 0.1 on the current epoch-32-unfreeze/epoch-36 checkpoint with the same complete connected 885-spectrum test protocol. It scores 22/52/66 versus 21/52/67 without bias: one more Top-1, Top-5 ties, and one fewer Top-10 hit. Metric changes are small and mixed, so leave bias disabled by default.
- `base24_from_epoch1_gated_peak_attention_encoder_unfreeze_seed42_manifest.json`: completed 36-epoch Base24 branch with zero-gated per-peak cross-attention and the spectrum encoder unfrozen from epoch 1; training used third-subset data and skipped validation. Under the same 100-candidate/32-attempt connected test protocol, epochs 24/30/36 scored 11/30/39, 9/40/57, and 11/34/49 Top1/5/10 hits. Epoch 36 remains below the current connected epoch36 model (14/51/64); validity, formula match/consistency, and reported similarity are lower, while uniqueness is higher. Do not promote this branch to the general default. MCES was skipped; see the manifest for exact metrics, output hash, and caveats.
- `base24_best36_connected_formula_repair_seed42_manifest.json`: complete 885-spectrum inference with both existing connectivity and formula-guided edge-repair flags. It leaves exact accuracy unchanged from connectivity alone, improves similarity/formula consistency, and reduces uniqueness; connectivity alone remains the preferred setting for now.
- `base36_projected_pairs_v4_seed42_manifest.json`: frozen-Base36 fragment-evidence cascade with projected parent-edge presence/type supervision restricted to predicted-support pairs. The complete 885-spectrum connected test scores 24/52/67 Top-1/5/10, gaining three Top-1 hits over Base36 while tying Top-5/10; it remains below the previous best cascade's 25/52/67.
- `base24_attention_freeze6_unfreeze6_seed42_manifest.json`: completed timing probe that unfreezes the spectrum encoder at epoch 30 after six frozen-encoder attention epochs and jointly fine-tunes to epoch 36. Under the same 885-spectrum, 100-candidate/32-attempt connected test, it scores 20/44/55 Top-1/5/10 hits: Top-1 rises by six against delayed epoch-33 unfreezing, while Top-5/10 fall by seven/nine. Keep the delayed-unfreeze epoch-36 checkpoint as the better balanced result.
- `base24_attention_freeze8_unfreeze4_seed42_manifest.json`: completed intermediate timing probe: keep the encoder frozen through epoch 32, then jointly fine-tune to epoch 36. It scored 21/52/67 under the same connected test protocol, exceeding both the epoch-30 and epoch-33 unfreeze schedules at all three cutoffs. Top-5/10 exceed MIST+MSNovelist; Top-1 remains four hits below. This was the historical highest-scoring Base24 epoch-36 checkpoint; its weights were deleted. The current default is the available 17/49/66 rebuild.
- `base36_rebuild_batch512_20261129.md`: full from-scratch 24→36 retraining record, exact configs/data/checkpoint hashes, detached restart commands, and full paired 885-spectrum evaluation. It scores 17/49/66, only 4/3/1 hits below the historical 21/52/67, and improves over the saved 8/32/55 retrain.
- `legacy_periodic_checkpoint_cleanup.json`: removed 144 unreferenced periodic epoch/step weights from the 2026-10-29 legacy pretraining ablation after recording their paths and SHA-256 values on the server; best/latest weights, logs, configs, per-epoch metrics, and summary were retained (4.87 GB reclaimed).
- `evaluation_protocol.json`: ranking, filtering, matching, and metric definitions for candidate-budget comparisons.
- `shard_aggregate_summary.json`: saved aggregate for the complete control shards.
- `config_snapshots/`: immutable copies of the original run configs used by the registered experiments.

## Reuse index (check before running anything)

| Question / experiment | Reuse this record | Existing result to reuse | Scope |
|---|---|---|---|
| Base24 representation, encoder, and valence-projection comparisons | `base24_validation_registry.json` and `base24_validation_registry.md` | Paths and per-run summaries in `runs`; validation shards and aggregates are on HPC under those paths | NIST20 validation; use the recorded checkpoint hash and sampling protocol |
| 100 generated candidates per spectrum | `candidate_budget_100_run_manifest.json` and the `candidate_budget_100` entry in `base24_validation_registry.json` | `checkpoints/goal_accuracy_diagnostics_20261119/candidate_budget_100_n876/candidate_budget_curve_results.json` and `.csv` | Full 876-spectrum validation; 100 draws, chunks of 20, 8 final-step attempts |
| Cached candidate-ranker diagnostics | `candidate_ranking_offline_audit.md` | The 100-draw curve report and two 200-spectrum OOF evidence reports under `checkpoints/fullmethod_*_seed42_quick200/` | No new inference; Top-1 OOF fusion chose frequency-only in every fold, and saved fragment-evidence features added no exact hits |
| 8 vs 32 final-step attempts | `base24_validation_registry.json` → `existing_sampling_budget_experiments.final_step_attempts_8_vs_32` | Paired report under `checkpoints/fullmethod_finalattempts32_seed42_quick200/paired_vs_attempts8.json` | Paired 200-spectrum validation subset only; do not present as a full-set result |
| Per-peak spectrum cross-attention continuation | `base_peak_attention_run_manifest.json` | Best and fixed-epoch validation outputs under `checkpoints/base_peak_attention_seed42_24to36/{control,peak_attention}/`; includes paired comparisons and checkpoint hashes | Complete 876-spectrum validation; no need to retrain or resample these arms |
| Bond-positive weight 1.0 vs 1.5 | `bond_weight_ablation_run_manifest.json` | Paired report and ranking diagnoses under `checkpoints/base_bond_weight_seed42_24to28/` | Complete 876-spectrum validation; weight 1.5 did not improve outcomes |
| High-noise-only positive-bond weight (screen complete) | `base_highnoise_bond_weight_run_manifest.json` and `config_snapshots/base_highnoise_bond_weight_1p5_global_only.yaml` | Paired outputs and ranking diagnoses under `checkpoints/base_highnoise_bond_weight_seed42_24to28/`; mixed results, so full validation was not run | Reuses the weight-1.0 control; same 200 validation spectra, 10 candidates, 8 final-step attempts; only t-normalized ≥0.5 uses weight 1.5 |
| Timestep-250 high-noise weight 1.25 vs 1.0 control | `highnoise_t250_w125_run_manifest.json` and its two `highnoise_t250_*_global_only.yaml` snapshots | Validation and test JSON/JSONL plus paired bootstrap under `checkpoints/high_noise_bond_weight_seed42_t250_w125/` | Full 885-spectrum test already sampled; do not rerun. Batch sizes differ, so this is not a clean causal ablation. |
| Matched Base24→28 high-noise weight 1.0 vs 1.25 | `highnoise_matched_base24to28_run_manifest.json` and the control/treatment generated config snapshots | Existing run root: `checkpoints/high_noise_weight_matched_base24to28_seed42_bs16/` | Complete 200-spectrum screen; do not repeat or expand this treatment to full validation. Uses 10 candidates and 8 final-step attempts; no test set use. |
| Base24 spectral-condition intervention | `base24_spectrum_condition_intervention_manifest.json` | Complete outputs and InChIKey/paired report under `checkpoints/experiment_nist20_third_cascade_base24_supervised12_gpu12/diagnostics/base24_spectrum_condition_seed42_n57_attempts32/` | 57 selected NIST20 validation spectra, same Base24 checkpoint, formula and sampling seed; do not rerun. |
| Matched Base24 valence-projection continuation | `base24_valence_projection_matched_plan.json`, `base24_valence_projection_run_manifest.json`, and `config_snapshots/base24_valence_projection_{control,treatment}.yaml` | Paired checkpoints and 128-spectrum screen under `checkpoints/base24_valence_projection_seed42_24to28/` | Completed: exact hits tie (2/128 Top-1, 4/128 Top-5/10); validity rises 4.53 percentage points, while Top-5/10 similarity declines slightly. Paired intervals for accuracy and similarity include zero; do not expand to full validation. |
| Final NIST20 test comparison, 10 candidates/spectrum | `nist20_test_top10_comparison_manifest.json` plus `full_method_cascade_supervised.yaml` | Existing candidates and post-hoc InChIKey metrics under `checkpoints/nist20_third_top10_seed42/`; baseline CSV under `checkpoints/experiment_nist20_third/baseline_comparison/report/summary.csv` | Reuse these saved results; do not sample the test set again. The report's InChIKey accuracy came from post-hoc recalculation on the saved candidates. |
| Best epoch-36 low-LR continuation | `base24_best36_low_lr_continuation_seed42_manifest.json` | Epoch-42 checkpoint and complete 100-candidate outputs under `checkpoints/runs/base24_gated_peak_attention_encoder_unfreeze_best36_lr1e5_no_validation_seed42/` | Reuse epoch 36 as the preferred checkpoint; epoch 42 is not a consistent improvement. MCES was skipped after all candidates were persisted. |
| Best epoch-36 connected inference | `base24_best36_require_connected_seed42_manifest.json` | Complete 100-candidate outputs under `checkpoints/runs/base24_gated_peak_attention_encoder_unfreeze_best36_require_connected_seed42/test_best36_seed42/` | Reuse the saved output. Top-5/10 improved against MIST+MSNovelist, Top-1 did not; this remains an internal test comparison and should not be treated as an untouched benchmark result. |
| Epoch-36 connected + bond bias 0.1 inference | `base24_best36_connected_bias01_seed42_manifest.json` | Complete 100-candidate outputs under `checkpoints/runs/base24_gated_peak_attention_encoder_unfreeze_best36_connected_bias01_seed42/test_best36_seed42/` | Experimental option for later selection. Top-1 ties connectivity-only; Top-5/10 improve by 2/1 hits, with small metric tradeoffs. |
| Current best checkpoint + connected bias 0.1 | `base24_epoch36_connected_bias01_unfreeze32_seed42_manifest.json` | Complete 100-candidate outputs under `checkpoints/runs/base24_attention_freeze8_unfreeze4_seed42/test_epoch36_connected_bias01/` | 22/52/66 versus 21/52/67 without bias; small trade-off, not a consistent gain. |

Use the run manifests as the source of truth for the exact config, checkpoint, data hashes, seed, candidate count, retry count, and artifact completion state. The JSONL progress files preserve per-spectrum candidates and are reusable for alternate metrics, ranking diagnoses, and paired InChIKey comparisons. If a requested metric can be recomputed from those saved rows, recompute it from the artifacts instead of invoking model inference again.

## Latest reusable result: Base24 spectrum-condition intervention

The exact model config for this intervention is already saved locally as `config_snapshots/base24_official_global_only.yaml`; its SHA-256 matches the server `run_config.yaml` (`bf4ef4d94a43b8693decea4e4ad90b58a0c4c95ac475c5410ec682d460de7552`). The intervention-specific settings are in `base24_spectrum_condition_intervention_manifest.json`: Base24 `global_only`, epoch 24, seed 42, 57 matched validation spectra, 5 candidates/spectrum, 32 final-step attempts, and original/zeroed/same-formula-donor spectrum arms. The complete candidate JSON/JSONL files and the same-noise NLL report are already saved under the manifest's HPC `run_dir`; reuse those files for any follow-up metric or paired analysis. No test data was used. The manifest also records the exact checkpoint, input/reference/donor hashes, output hashes, and the interpretation limits.

The records in this folder are the durable local experiment index and include the small configs, aggregate reports, and checksums. Large model checkpoints and per-spectrum candidate files remain on HPC to avoid duplicating hundreds of megabytes; their exact server paths and hashes are recorded. Before launching a run, check this index and the corresponding HPC artifact path. If the output exists and its manifest says `complete`, recalculate requested metrics from the saved candidates instead of sampling again.

## Completed Base24 valence-projection screen

The paired configs and exact source/data hashes for the Base24 differentiable valence-projection comparison are saved in `base24_valence_projection_matched_plan.json`; completed outcomes are in `base24_valence_projection_run_manifest.json`. The control and treatment YAMLs differ only by `model.base_valence_projection`. In the enabled arm, the projection's `guided_probs` feed the diffusion NLL and receive gradients. Both arms resumed the same epoch-24 checkpoint and optimizer state to epoch 28. On the pre-registered 128-spectrum validation subset, exact hits tied (2/128 Top-1, 4/128 Top-5/10), while validity improved and structural similarity declined slightly; paired intervals for accuracy and similarity include zero. Preserve these artifacts, but do not expand this treatment to full validation without a stronger screen.

Use the shared `configs/config.yaml` for all runs. Apply experiment-specific options through CLI overrides, for example `--set model.ablation=global_only --set model.base_valence_projection=true`; sampling defaults are 100 candidates and 32 final-step attempts, with `--samples-per-input` and `--final-step-attempts` available for per-run overrides. Preserve the paired historical artifacts above as the record of the completed projection screen.

The existing 100-draw validation pool and the 8-vs-32 final-step-attempt comparison both used the same Full Method `cascade_supervised/latest.pt` checkpoint (SHA-256 `d7cd6449d95f1681985aa546565e120b327f4ac84fea3e7ad738207581cfbc83`). Reuse those outputs when reasoning about candidate count or retries; they are not pure Base-only comparisons, and repeating them with that checkpoint adds no evidence.

## Base24 global-only test run: 100 candidates / 32 attempts

The full run record is `base24_non_kekule_projection_seed42_test100_manifest.json`; the exact server `run_config.yaml` is preserved at `config_snapshots/base24_non_kekule_projection_seed42_run_config.yaml`. Training completed 24 epochs on the NIST20 third-subset training data. The saved model is `checkpoints/base24_non_kekule_projection_seed42/global_only/latest.pt` (seed 42; SHA-256 is in the manifest). The configuration used `model.base_valence_projection=true` and `dataset.kekulize_aromatic_bonds=false`, so this is the projection-enabled non-Kekulé Base24 variant rather than a plain unmodified Base24 control.

All 885 test spectra were sampled with 100 candidates and 32 final-step attempts. The test input and reference hashes match the historical MIST comparison. The top-10 report is on the HPC at `checkpoints/runs/base24_non_kekule_projection_seed42/comparison_top10/report/summary.csv`.

| Model | Accuracy@1 | Accuracy@5 | Accuracy@10 | MCES@10 | Tanimoto@10 | Morgan Tanimoto@10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Base24 global-only projection (100/32) | 1.47% | 3.62% | 5.08% | 12.0458 | 0.4073 | 0.2719 |
| MIST+Neuraldecipher | 3.28% | 4.75% | 5.54% | 29.0169 | 0.2418 | 0.2043 |
| MIST+MolForge | 0.68% | 2.60% | 3.05% | 33.0345 | 0.1592 | 0.1527 |
| MIST+MSNovelist | 2.82% | 5.65% | 5.99% | 38.5791 | 0.1127 | 0.1028 |

The Base24 variant exceeds MolForge on exact accuracy and exceeds all three baselines on the reported MCES and fingerprint-similarity metrics. Its Top-10 accuracy remains below Neuraldecipher and MSNovelist; it does not beat the strongest baseline on exact-match accuracy. MCES evaluation emitted solver “not solved” warnings for some pairs under the 11-second limit, so interpret MCES values with that time-limit caveat. Sampling completed and all shard progress was saved; the sampler was stopped during its slower built-in MCES pass, and the merged candidate file was reconstructed from those complete progress rows before running the shared comparison evaluator. No inference samples were regenerated.

The duplicate `checkpoint_epoch24.pt` was removed after verifying its SHA-256 exactly matched `latest.pt`; `latest.pt` and `best.pt` remain. Other historical and registered checkpoint runs are preserved.

Large checkpoints and detailed outputs intentionally remain on HPC; the tracked records and config snapshots are enough to identify and verify them. Before a new run, compare its checkpoint/config/data hashes and sampling settings with this index. Matching complete artifacts should be reused; changed settings get a new output directory and manifest entry.

The corresponding full outputs, checkpoints, and logs are in the HPC `checkpoints/` paths cited in the records. Preserve those directories; don't rerun a registered run just to recreate summary metrics.

## Record every new run

For each new experiment, save beside its HPC outputs and register it here:

1. The exact `run_config.yaml` and sampling config; copy configs into `experiment_records/config_snapshots/` as well.
2. A manifest with run name, purpose, source checkpoint path and SHA-256, config SHA-256, Git commit, dataset/split and input SHA-256, seed, training epochs, graph representation, candidate count, retry count, shard assignments, GPU IDs, output paths, and completion state.
3. Complete shard JSON/JSONL files, logs, merged output, and metrics. Preserve incomplete progress files for resumption; mark them incomplete in the manifest.
4. A concise result summary with the metric definitions and comparison limits. Never overwrite a prior run; use a new output directory when any setting changes.

Before launching, check the registry and output directory for matching complete artifacts. Reuse existing checkpoints/results when the configuration and data hash match.

If an earlier run is missing launch metadata (for example, the exact source checkpoint or execution commit), record it as unknown rather than reconstructing it from filenames. Record known confounds such as batch-size or checkpoint-selection differences before interpreting results.

## Base per-peak conditioning comparison (complete)

See `base_peak_attention_run_manifest.json` for the live run state, exact source checkpoint and data hashes, configs, GPU allocation, checkpoint hashes, best-checkpoint validation results, and paired InChIKey comparisons. The paired control and per-peak cross-attention arm both continued from the same Base24 checkpoint. Best-checkpoint and fixed-epoch-36 validation are complete. Full metrics and paired InChIKey hit comparisons are in the run manifest, with complete outputs on the HPC. Do not relaunch either arm.

`base_peak_attention_matched_continuation_plan.json` is the original immutable protocol/plan. The run manifest is the authoritative status and results record. Full checkpoints, configs, logs, shards, paired comparisons, and merged results remain under `checkpoints/base_peak_attention_seed42_24to36/` and `checkpoints/experiment_registry/` on the HPC. The matched control performed better than per-peak cross-attention at fixed epoch 36 across validity, formula match, Morgan similarity, and Top-5/Top-10 exact accuracy; see the manifest for values and checkpoint-selection caveats.

- base36_fragment_union_validation_20261206.json: paired 876-spectrum validation candidate-pool screen for the preserved Base36 and projected-pairs checkpoints; seed 42, matched sampling, one GPU per model, and no test tuning.

## Base36 per-peak asynchronous fragment routing (2026-12-10)

See `base36_fragment_peak_async_20261210.json` for the hypothesis, architecture change, frozen Base36 source, training phases, validation gates, and artifact status. The implementation adds a learned per-peak gate conditioned on peak representation, predicted fragment confidence, and diffusion time; it does not change sampling budgets or continue Base36 past epoch 36. Code/config/launcher are in Git; HPC checkpoints and evaluation artifacts live under the experiment directory named in the manifest.

## Fragment evidence flow and capacity-constrained mapping screen (2026-12-12)

See `fragment_evidence_dataflow_analysis_20261212.md` for the generation-to-logit audit. The follow-up validation-only screen is specified in `base36_fragment_capacity_mapping_screen_20261212.json`: it changes only local-to-parent mapping to cap expected active assignment mass at one per parent atom, reuses the saved checkpoint and existing first-64 seed-43 baseline, and skips MCES/test. The launch script and treatment config are tracked; HPC output is isolated under the manifest output directory.
