# Experiment records

This directory is the lightweight, version-controlled index for reusable experiment artifacts. Large checkpoints and full per-spectrum outputs stay on the HPC server; the records here preserve their paths, hashes, configs, protocols, and headline results so completed work is not repeated.

## Existing completed records

- `base24_validation_registry.md` / `.json`: Base24, Kekulé representation, differentiable valence projection, encoder reuse, and paired validation results.
- `candidate_budget_100_run_manifest.json`: exact spectrum/chunk assignment and input hash for the 100-draw validation run.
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

## Planned Base per-peak conditioning comparison

See `base_peak_attention_matched_continuation_plan.json`. It specifies a paired control and per-peak cross-attention run initialized from the same Base24 checkpoint. This is a plan only; no run results are recorded until both jobs and matching validation sampling complete.
