# Decoder checkpoint cleanup — 2026-12-15

Cleanup was carried out after the user approved the proposed scope. No training, sampling, or audit process was active. The project root was verified as `/hpc2hdd/home/fye374/LDX/MSMS-Diffusion` before deletion.

## Removed

- Removed 7 pilot checkpoint files (`*.pt`) under `checkpoints/decoders/fragment_bond_reliability_20261214_pilot/`. Configs, manifests, and diagnostic reports remain.
- Removed 55 checkpoint files (`*.pt`) from obsolete arms under `checkpoints/decoders/fragment_reliability/`: `02_stage2_control_13ep`, `02_stage2_singleton_map_13ep`, `03_stage3_control_13ep`, `03_stage3_epoch12_complete_pilot100`, `03_stage3_epoch12_complete_pilot452`, `03_stage3_noharm_from_full12_pilot100`, `03_stage3_pilot_from_stage2_epoch7`, `03_stage3_pilot_jointpresence_extend_to452`, and `03_stage3_pilot_jointpresence_from_stage2_epoch7`. Their run configs, metrics, and non-checkpoint diagnostics remain.
- Removed 6 byte-identical final checkpoint copies from the retained current Stage 2 and Stage 3 arms. Each arm keeps `latest.pt` and all distinct intermediate step checkpoints.
- Removed the metadata-only interrupted directories `checkpoints/decoders/fragment_fix/` and `checkpoints/decoders/fragment_pipeline_20261214_trust_gate_refinement/`.
- Removed `checkpoints/decoders/fragment_opt_20261214_screen01/`, which contained no model weights. Its results and hashes are summarized in `fragment_opt_screen_20261214.md`.

Total removed: **68 checkpoint files plus 3 directories; 4,299,535,432 bytes** (about 4.00 GiB). No Base36 or completed full-pipeline checkpoint was deleted.

## Retained checkpoint hashes

| Purpose | Path | SHA-256 |
| --- | --- | --- |
| Base36 reference | `checkpoints/decoders/base36/checkpoint_epoch36.pt` | `25150b8a3dd90bcd6a9c2e81e3690268403dec42249d0966181a0d5f7f5e41f9` |
| Current Stage 2 | `checkpoints/decoders/fragment_reliability/02_stage2/latest.pt` | `a0be4e94b29f5eb6c864e286f1189fd46d9c1d1c6643320bb720b2fd2984d87c` |
| Current Stage 3 pilot | `checkpoints/decoders/fragment_reliability/03_stage3_projection_rank_13ep/latest.pt` | `302fe86f49522d7494e7205f5bb3cf1fc8551d756b1b81614c98c9ed919c99b9` |
| Previously evaluated Stage 2 | `checkpoints/decoders/fragment_pipeline_20261214_stage2_stage3_diag/02_fragment_branch/latest.pt` | `bcd72e6c37ee454feac13b16a580f193ba002de6b83d8af731937bd491eee1a6` |
| Previously evaluated Stage 3 | `checkpoints/decoders/fragment_pipeline_20261214_stage2_stage3_diag/03_projection_corrector/latest.pt` | `ed9dbf64a5a4a21516e56b3fad776c5e45f6bcf8f16a243ca1f7acbdd57191d0` |

All five hashes were checked before and after cleanup. The retained earlier full pipeline is the one with the recorded 13/36/61 result; its weights and evaluation outputs remain.

## Future output naming

New fragment runs should use short stage paths such as `checkpoints/decoders/fragments/stage2/` and `checkpoints/decoders/fragments/stage3/`. Existing experiment directories were not moved, so their saved configs and historical commands continue to resolve.
