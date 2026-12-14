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

## Planned training

| Stage | Initialization and trainable scope | Data and optimization | New objective |
|---|---|---|---|
| 2 — fragment branch | Warm-start from previous Stage 2 epoch 12; Base36 and spectrum encoder stay frozen. Train through total epoch 20 (8 added epochs); reset optimizer at the objective change. | NIST20 third-subset annotated train; seed 42; 2 GPUs; batch 32/GPU; 32 local atoms; mapping top-k 4; existing Stage 2 optimizer settings. | `fragment_local_atom_type_loss_weight=0.25`; `fragment_mapping_singleton_loss_enabled=true`; existing local-bond/mapping weights retained. |
| 3 — projection/corrector | Warm-start from new Stage 2 epoch 20; Base36, spectrum encoder, and local fragment representation stay frozen; train parent mapping projections, peak-time gate, and edge corrector through total epoch 32 (12 added epochs); reset optimizer at phase boundary. | Same third-subset annotations; seed 42; 2 GPUs; batch 32/GPU; existing Stage 3 optimizer settings. | Existing projection-presence/type weights and `annotation_pairs` scope retained; `projected_edge_ranking_loss_weight=0.1`. |

The experiment has its own root directory, `checkpoints/decoders/fragment_pipeline_mapping_atomtype_20261214/`, with separate Stage 2 and Stage 3 subdirectories. It does not overwrite any parent weights. Training skips per-epoch validation. A fixed no-gradient validation diagnostic is run after each stage only to assess learning/overfit; it is not used for checkpoint selection or tuning. After Stage 3, run the declared 885-spectrum test evaluation once and compare all unified metrics with locked Base36 17/49/66 and FRIGID-FT 85/107/119, keeping the denominator at 885.

## Runtime record

Training has not started at the time of this record. Before launch, sync the exact Git commit to the server and verify both GPUs have no visible compute process. Keep periodic reporting low frequency and use checkpoint/epoch metrics for monitoring; do not create a separate `logs/` directory.
