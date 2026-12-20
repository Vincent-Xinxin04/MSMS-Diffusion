# Fragment pipeline mapping and atom supervision experiment

## Objective

Improve the existing Stage 2/3 fragment pipeline without modifying the immutable Base36 checkpoint. The 2026-12-14 evidence audit found weak atom localization, low local-bond precision/recall, and low-precision projected edge support. This run targets those measured gaps rather than increasing correction strength.

## Parent artifacts

- Base36: `checkpoints/decoders/base36/checkpoint_epoch36.pt`, SHA-256 `25150b8a3dd90bcd6a9c2e81e3690268403dec42249d0966181a0d5f7f5e41f9`.
- Previous Stage 2: `checkpoints/decoders/fragment_pipeline_20261214_stage2_stage3_diag/02_fragment_branch/latest.pt`, SHA-256 `bcd72e6c37ee454feac13b16a580f193ba002de6b83d8af731937bd491eee1a6`.
- Previous Stage 3: `checkpoints/decoders/fragment_pipeline_20261214_stage2_stage3_diag/03_projection_corrector/latest.pt`, SHA-256 `ed9dbf64a5a4a21516e56b3fad776c5e45f6bcf8f16a243ca1f7acbdd57191d0`.
- Root-cause diagnostic: `checkpoints/decoders/fragment_pipeline_20261214_stage2_stage3_diag/04_teacher_forced_audit/evidence_quality_validation.json`.

## Code change

Commit `3627307` adds optional direct local-atom element cross-entropy. Its target labels come from parent atom types under the existing Hungarian alignment. The same alignment can now supervise one-atom fragment mapping when explicitly enabled. Both features default off, preserving old runs and the Base36 model. Stage 3 also enables the already implemented listwise projected-edge ranking objective; it does not alter model architecture or Base36 weights.

## Input/mapping integrity check

On all 876 validation spectra, the loader produced 30,178 retained candidate mappings. For each, the heavy-element counts at the mapped parent atom indices exactly matched the candidate's annotated base formula: 0 mismatches. This supports correct index-to-parent alignment at the element-count level; it does not prove every mapped subgraph bond set is correct.

## Pipeline code audit findings

- `local_atom_logits` contributes to aggregate formula prediction and to the mapping score's atom-compatibility term, but the prior Stage 2 objective had no per-atom element classification loss. Thus the mapping prior depended on atom identities trained only through aggregate formula supervision. The new optional Stage 2 loss directly supervises that signal.
- One-atom mappings were excluded from both edge and mapping loss because mapping loss was masked by `length >= 2`. The new opt-in singleton flag restores mapping supervision where a fragment contains only one atom; no edge loss is created for such a fragment.
- Stage 2 sparse mode computes local heads only for peaks with selected annotation mappings. In ordinary inference, the model computes local heads for every peak. The configured peak-presence loss is zero, so peaks lacking annotation do not provide explicit negative supervision. Because absence of annotation can mean missing annotation rather than true absence of a fragment, this is a positive-unlabeled calibration gap; the current pipeline has not measured its effect separately.
- Local edge projection always selects up to 64 top-scoring local pairs per slot, even when all edge probabilities are weak. Their probabilities and mapping weights scale the support continuously, but there is no minimum-confidence cutoff. This can still spread low-confidence support and should be measured against annotated-peak-only and all-peak guidance before choosing a filter.
- The near-zero collision metric is computed after the capacity constraint, so excess assignments have already been clipped. Unmatched mass (43.44%) is the more informative current statistic; a raw pre-capacity collision diagnostic is still missing.

## Planned training

| Stage | Initialization and trainable scope | Data and optimization | New objective |
|---|---|---|---|
| 2 — fragment branch | Warm-start from previous Stage 2 epoch 12; Base36 and spectrum encoder stay frozen. Train through total epoch 20 (8 added epochs); reset optimizer at the objective change. | NIST20 third-subset annotated train; seed 42; 2 GPUs; batch 32/GPU; 32 local atoms; mapping top-k 4; existing Stage 2 optimizer settings. | `fragment_local_atom_type_loss_weight=0.25`; `fragment_mapping_singleton_loss_enabled=true`; existing local-bond/mapping weights retained. |
| 3 — projection/corrector | Warm-start from new Stage 2 epoch 20; Base36, spectrum encoder, and local fragment representation stay frozen; train parent mapping projections, peak-time gate, and edge corrector through total epoch 32 (12 added epochs); reset optimizer at phase boundary. | Same third-subset annotations; seed 42; 2 GPUs; batch 32/GPU; existing Stage 3 optimizer settings. | Existing projection-presence/type weights and `annotation_pairs` scope retained; `projected_edge_ranking_loss_weight=0.1`. |

The full experiment directory will be `checkpoints/decoders/fragment_opt_<run-id>/`, with `02_stage2/`, `03_stage3/`, and `04_evaluation/` subdirectories. It does not overwrite any parent weights. Training skips per-epoch validation. A fixed no-gradient validation diagnostic is run after each stage only to assess learning/overfit; it is not used for checkpoint selection or tuning. After Stage 3, run the declared 885-spectrum test evaluation once and compare all unified metrics with locked Base36 17/49/66 and FRIGID-FT 85/107/119, keeping the denominator at 885.

## Small-scale screen before the full run

The user authorized small-scale validation experiments before committing to the full Stage 2/3 schedule. The screen is launched by `experiment_records/run_fragment_opt_screen.sh <run-id>` and stores all artifacts under `checkpoints/decoders/fragment_opt_<run-id>/00_screen/`. It uses both available GPUs, seed 42, 80 optimizer updates per arm, per-GPU batch 32, BF16, the existing learning rate `2e-5`, weight decay `1e-4`, gradient clipping 1.0, and fresh optimizer state for each warm start. It does not use the test split or change parent weights.

| Screen | Paired comparison | Readout |
|---|---|---|
| Stage 2 atom/mapping loss | Same epoch-12 Stage 2 parent, 80 updates each: existing objective vs local atom-type CE `0.25` plus singleton mapping enabled | Fixed 100-spectrum validation audit: local atom localization, mapping membership/unmatched mass, local bond quality, projected support quality; also confirm the new loss is nonzero and learns. |
| Mapping spread | Same Stage 2 treatment checkpoint and 100 validation spectra: `mapping_topk=4` vs `mapping_topk=1`, inference only | Compare projected-edge precision/recall and local-bond evidence. Use this as a diagnostic proxy; retain top-4 unless top-1 has a clear precision gain without losing too much recall. |
| Stage 3 ranking objective | Same treatment Stage 2 checkpoint, 80 updates each: ranking weight `0.0` vs `0.1` | Compare ranking loss, fixed 100-spectrum t=300/100/20 correction audits, and fix/harm counts. |

The screen is a feasibility check, not a final quality claim. If an arm is too short to move validation metrics, inspect its component losses and extend only that screen before paying for the full run. Proceed to the planned 8-epoch Stage 2 continuation and 12-epoch Stage 3 continuation only after the screen shows the new supervision is active and does not materially harm evidence quality. The full run uses the same two GPUs, seed 42, per-GPU batch 32, BF16 and learning rate `2e-5`; optimizer state resets at each objective boundary. `train.py` caps its warmup to 5% of the planned updates (about 181 updates for the 8-epoch Stage 2 continuation and 272 for the 12-epoch Stage 3 continuation, at the recorded 452 updates/epoch). A final fixed validation diagnostic checks learning/overfit but does not select checkpoints. Then run one 885-spectrum test evaluation with 100 candidates, 32 final-step attempts, connectedness filtering, no formula-guided repair, zero bond-presence bias, and skip MCES as previously requested. Keep the full denominator 885 and compare candidate-pool oracle as well as Top1/5/10 with Base36 and FRIGID.

The launcher's stdout is discarded; it creates no `logs/` directory or console log. Structured configs, stage manifests, epoch metrics, diagnostics, and checkpoints remain inside the experiment folder.

## Runtime record

The first Stage 2 launch used commit `ef6d994` and both GPUs. At the user's subsequent instruction it was terminated after the phase-start diagnostic. The process may have performed in-memory updates before termination, but it wrote no checkpoint or epoch metric, so none of those updates are resumable. The only files retained under `checkpoints/decoders/fragment_fix/02_stage2/` are the launch manifest, resolved run config, phase-start diagnostic, and launcher PID. Base36 and parent Stage 2/3 hashes were verified unchanged, and both GPUs returned to their 1.6 GiB idle baseline. Do not resume training until the user directs it.

The server-only `checkpoints/benchmarks/` directory (7.9 MiB, ignored by Git, no active benchmark process) was removed at the user's request. Historical records may still mention it as the original location of completed timing artifacts; those paths are historical and the deleted artifacts are not guaranteed to exist. Do not recreate that directory. Future artifacts belong under `checkpoints/decoders/<experiment>/`, organized with short stage names such as `02_stage2/` and `03_stage3/`. Do not create a separate `logs/` directory. Keep periodic reporting low frequency and monitor with run metadata and checkpoint metrics.
