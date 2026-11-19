# Experiment records

This directory is the lightweight, version-controlled index for reusable experiment artifacts. Large checkpoints and full per-spectrum outputs stay on the HPC server; the records here preserve their paths, hashes, configs, protocols, and headline results so completed work is not repeated.

## Existing completed records

- `base24_validation_registry.md` / `.json`: Base24, Kekulé representation, differentiable valence projection, encoder reuse, and paired validation results.
- `candidate_budget_100_run_manifest.json`: exact spectrum/chunk assignment and input hash for the 100-draw validation run.
- `bond_weight_ablation_run_manifest.json`: matched 24-to-28 continuation with bond-positive weight 1.0 vs 1.5, paired InChIKey hits, candidate-pool diagnosis, checkpoints, configs, and artifact hashes.
- `evaluation_protocol.json`: ranking, filtering, matching, and metric definitions for candidate-budget comparisons.
- `shard_aggregate_summary.json`: saved aggregate for the complete control shards.
- `config_snapshots/`: immutable copies of the original run configs used by the registered experiments.

The corresponding full outputs, checkpoints, and logs are in the HPC `checkpoints/` paths cited in the records. Preserve those directories; don't rerun a registered run just to recreate summary metrics.

## Record every new run

For each new experiment, save beside its HPC outputs:

1. The exact `run_config.yaml` and sampling config; also copy configs into `checkpoints/experiment_registry/config_snapshots/`.
2. A manifest with run name, purpose, source checkpoint path and SHA-256, config SHA-256, Git commit, dataset/split and input SHA-256, seed, training epochs, graph representation, candidate count, retry count, shard assignments, GPU IDs, output paths, and completion state.
3. Complete shard JSON/JSONL files, logs, merged output, and metrics. Preserve incomplete progress files for resumption; mark them incomplete in the manifest.
4. A concise result summary with the metric definitions and comparison limits. Never overwrite a prior run; use a new output directory when any setting changes.

Before launching, check the registry and output directory for matching complete artifacts. Reuse existing checkpoints/results when the configuration and data hash match.

## Base per-peak conditioning comparison (complete)

See `base_peak_attention_run_manifest.json` for the live run state, exact source checkpoint and data hashes, configs, GPU allocation, checkpoint hashes, best-checkpoint validation results, and paired InChIKey comparisons. The paired control and per-peak cross-attention arm both continued from the same Base24 checkpoint. Best-checkpoint and fixed-epoch-36 validation are complete. Full metrics and paired InChIKey hit comparisons are in the run manifest, with complete outputs on the HPC. Do not relaunch either arm.

`base_peak_attention_matched_continuation_plan.json` is the original immutable protocol/plan. The run manifest is the authoritative status and results record. Full checkpoints, configs, logs, shards, paired comparisons, and merged results remain under `checkpoints/base_peak_attention_seed42_24to36/` and `checkpoints/experiment_registry/` on the HPC. The matched control performed better than per-peak cross-attention at fixed epoch 36 across validity, formula match, Morgan similarity, and Top-5/Top-10 exact accuracy; see the manifest for values and checkpoint-selection caveats.
