# Fragment mapping Sinkhorn screen (validation only)

## Status and decision

- **Completed:** both arms finished normally (`exit=0`) on 64/64 validation spectra. The launcher and watchdog exited; the watchdog confirmed both worker PIDs were already absent at 21:25:45 server local time. The workers finished at 21:10:45, for 45 minutes total wall time.
- **Decision:** stop this direction at the screen. Sinkhorn did not improve project exact-match Accuracy@1/5/10, so the predeclared gate for scaling was not met. Do not train a larger Sinkhorn model and do not evaluate it on test. This is a directional 64-spectrum validation result, not a full-validation claim.
- MCES was skipped. No test data, MIST, or reranker was used.

## Controlled comparison

Single changed setting: fragment-to-parent mapping assignment (`independent` control vs `sinkhorn` treatment; 8 Sinkhorn iterations). Both used the same fragment checkpoint, validation spectra, references, seed, candidates, decoding settings, and common random numbers.

| Setting | Value |
|---|---|
| Validation input | `checkpoints/decoders/fragment_sinkhorn_mapping_screen_20261212/validation_first64.jsonl` |
| Split/source indices | Third-subset validation, source indices 0–63; denominator 64 |
| Validation input SHA256 | `c27e79a464c764b4fb41d484470973557d85de1c5abb91169753c1e4756a0c9b` |
| Reference set | Third-subset validation references |
| Checkpoint | `checkpoints/decoders/base36_fragment_peak_async_20261210/seed42/joint_from_start/last_epoch.pt` |
| Checkpoint SHA256 | `891dfbba25322fa0d6869242003f4bdaea50e68fdaa9e7fa10fb9b02fb5d3ed9` |
| Checkpoint run config SHA256 | `6d26537b1f59d23e4b73cec618b22e652d69a301cd35505d498e8313c9b447a5` |
| Code commit | `31c69ca0f8a405e56bd9a6748f45577c4b39339c` |
| Seed / candidates | 43 / 100 per spectrum (6,400 per arm) |
| Final-step attempts | 32 |
| Common random numbers | Enabled; trace steps 500, 250, 100, 20, 1 |
| Other fixed settings | Connected candidates only; metric workers 1; MCES skipped |
| Devices | Independent: GPU 0; Sinkhorn: GPU 1 |
| Runtime | 45 min wall clock; evaluator inference-time metric is reported separately below |

The run manifest records all model settings and output paths. Per-spectrum predictions, full project metrics, progress streams, state files, console output, run manifest, and input/checkpoint hashes remain in the experiment directory on the server. `pair_status.txt` records `independent_exit=0 sinkhorn_exit=0`.

The manifest's top-level `status` and per-arm status fields were not finalized by the launcher and still say `running`; the authoritative terminal evidence is `pair_status.txt` plus the watchdog's `stop_status.txt`. The launcher's `worker.pid` files (1573621 and 1573622) are the background arm process IDs used by the watchdog. The manifest's arm `pid` fields (1573623 and 1573624) refer to the child Python processes. The watchdog found both background arm processes absent at the deadline; the earlier exit statuses are both zero. The server-side files were not edited directly.

SHA256 of the terminal outputs as checked after completion:

| File | SHA256 |
|---|---|
| `experiment_manifest.json` | `8dda9d45ddcc7dbd7d9043085880c31076488ac94a3a2d484da4fb30cbc53730` |
| `pair_status.txt` | `cdc5ffebdc48d09970e9d29691e15d0db8002adbebbafcc24494e64fe862477b` |
| `stop_status.txt` | `fa027011477dbcfd00c64c887113c0d510b671178b0b3de31159c45b862c0f39` |
| `independent/samples.json` (predictions and full metrics) | `47ccafadc1e99c513683d12579a0848d13e05d059fa395ff498064b050c9fb81` |
| `sinkhorn/samples.json` (predictions and full metrics) | `1d316e7fdec41e1e1cc5a4c3d271a5b3bf6fca317fcab0b8f480f64ff2296a77` |
| `independent/samples.json.progress.jsonl` | `de47d077de6d2d61b2aa496c1a040b35ac7c4c3277b09b24d96f47b5f3af93d3` |
| `sinkhorn/samples.json.progress.jsonl` | `7ce9e5cbea8ac95f67a6725db6915d1a86d07879b3c8587447ab5b6881df5b10` |
| `independent/console.txt` | `0b4524cdd203816b676b8b30a76911c144c758b7373a832ebd6ada4534146214` |
| `sinkhorn/console.txt` | `aac9ef96aa035ca642dba6703c86c5d4e267721c6cfeacac83c8336b379a1bb8` |

## Project evaluator metrics

These are the stored full-denominator metrics from the project evaluator. Count columns use the 64-spectrum denominator. MCES was explicitly skipped.

| Metric | Independent | Sinkhorn |
|---|---:|---:|
| Accuracy@1 | 1/64 (0.015625) | 1/64 (0.015625) |
| Accuracy@5 | 3/64 (0.046875) | 3/64 (0.046875) |
| Accuracy@10 | 5/64 (0.078125) | 5/64 (0.078125) |
| exact_match | 0.015625 | 0.015625 |
| top1_exact_match | 0.015625 | 0.015625 |
| topk_exact_match | 0.09375 | 0.09375 |
| candidate_exact_match | 0.0009375 | 0.0009375 |
| MRR@10 | 0.030251736111111112 | 0.031032986111111112 |
| FGSim | 0.6864605849656777 | 0.6702491731047817 |
| Formula Consistency | 0.9546875 | 0.95625 |
| formula_match | 0.33125 | 0.33265625 |
| initial_formula_match | 0.25765625 | 0.25765625 |
| initial_validity | 0.5753125 | 0.571875 |
| validity | 0.6159375 | 0.61484375 |
| raw_connected_validity | 0.5068750000000001 | 0.5071875000000001 |
| raw_connected_formula_at5 | 0.65625 | 0.609375 |
| uniqueness | 0.8916793505834602 | 0.8927573062261753 |
| Morgan Tanimoto@1 | 0.21598078828327444 | 0.21891439527711404 |
| Morgan Tanimoto@5 | 0.31311083324690325 | 0.3124229819726769 |
| Morgan Tanimoto@10 | 0.37629858399998156 | 0.370604370844883163 |
| Tanimoto@1 | 0.3064191221839882 | 0.312705886337107 |
| Tanimoto@5 | 0.4146174633044849 | 0.41900349590498104 |
| Tanimoto@10 | 0.49406748189043337 | 0.49107719407229533 |
| raw_morgan_top1 | 0.12276098282716955 | 0.11205220274958473 |
| raw_morgan_top5 | 0.2206721083623805 | 0.21482652969325067 |
| Inference Time (seconds, evaluator field) | 39.61423442719388 | 41.98756759549724 |
| spectrum_count / reference_count / raw_reference_count | 64 / 64 / 64 | 64 / 64 / 64 |
| sampled_candidate_count | 6,400 | 6,400 |
| samples_per_input | 100 | 100 |
| final_step_attempts_per_candidate | 32 | 32 |
| MCES evaluation | skipped by request | skipped by request |
| MCES@1 / @5 / @10 | null / null / null | null / null / null |
| MCES timeouts | 0 | 0 |
| detailed_failure_graphs_saved | 100 | 100 |

Decode failure counts (initial → final):

| Failure | Independent | Sinkhorn |
|---|---:|---:|
| `sanitize:AtomKekulizeException` | 79 → 41 | 83 → 42 |
| `sanitize:AtomValenceException` | 459 → 343 | 464 → 340 |
| `sanitize:KekulizeException` | 2,180 → 2,074 | 2,193 → 2,083 |

## Paired prediction comparison

From the saved candidates, ranked by stored ranking score and canonicalized with RDKit for exact comparison:

- Top-1 candidate changed on 15/64 spectra; 49/64 were identical.
- Exact-hit ranks changed only for validation input index 36, moving from rank 5 to rank 4. This did not change Top-5 or Top-10 hit membership.
- No Top-1 correction, no new Top-5 hit, and no new Top-10 hit; there were also no losses at those cutoffs. Counts stayed 1/64, 3/64, and 5/64.
- Evaluator inference-time field increased by 2.37 seconds (about 6.0%). Similarity and validity metrics moved in mixed directions.

## Read-only evidence-to-ranking trace summary

The saved `chain_trace` rows cover all 64 spectra in each arm at steps 500, 250, 100, 20, and 1. The values below are means across spectra for the trace-reported fragment support coverage, absolute class-probability change, and bond argmax-change fraction.

| Step | Coverage: independent → Sinkhorn | Mean class-probability change: independent → Sinkhorn | Bond argmax changed: independent → Sinkhorn |
|---:|---:|---:|---:|
| 500 | 0.9282 → 0.8543 | 0 → 0 | 0 → 0 |
| 250 | 0.9882 → 0.9600 | 0.007314 → 0.007243 | 0.000680 → 0.000688 |
| 100 | 0.9865 → 0.9696 | 0.004206 → 0.004216 | 0.000309 → 0.000323 |
| 20 | 0.9814 → 0.9627 | 0.002844 → 0.002845 | 0.000027 → 0.000023 |
| 1 | 0.9804 → 0.9613 | 0.002694 → 0.002695 | 0.000002 → 0.000002 |

Across recorded steps, Sinkhorn lowered the trace's support-coverage measure and reduced mean absolute edge-correction magnitude (about 2.1–2.4 units), while class-probability changes and bond argmax changes remained nearly the same. This localizes a difference at the assignment/support-correction stage, but the measured downstream logit/probability effect is very small and did not change Top-1/5/10 exact-match counts. This is evidence about the two tested assignment settings only; it does not establish that fragment evidence is generally uninformative.

## Conclusion

On this screen, Sinkhorn changes the ranked structures but does not provide an exact-match gain. Its small rank movement for one existing Top-5 hit does not meet the Top-1 improvement gate, and the evaluator inference-time field is slower. Stop this assignment-mapping direction; keep both arms' prediction files and metrics as the record. Continue fragment-branch diagnosis through the existing data-flow evidence rather than scaling this method.
