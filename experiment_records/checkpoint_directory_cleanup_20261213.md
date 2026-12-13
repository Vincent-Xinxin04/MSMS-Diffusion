# Checkpoint and documentation cleanup (2026-12-13)

## Retention policy

- Keep the Base36 epoch-36 checkpoint at `checkpoints/decoders/base36/checkpoint_epoch36.pt`, SHA-256 `25150b8a3dd90bcd6a9c2e81e3690268403dec42249d0966181a0d5f7f5e41f9`, as the sole decoder model.
- Keep its compact provenance and evaluation archive under `checkpoints/archive/base36/`.
- Keep the locked Base36/baseline comparison bundle at `checkpoints/archive/baseline_comparison/`; it contains the common 885-spectrum inputs/references, saved Base36 predictions, metrics, and lock manifest.
- Preserve experiment descriptions and results in `experiment_records/`.
- Remove non-Base36 decoder checkpoints and intermediate/duplicate Base36 phase weights only after verifying the retained epoch-36 checkpoint and test result.
- Do not remove encoder checkpoints.

## Directory cleanup

The three Markdown experiment reports formerly under `docs/experiments/` were moved unchanged into `experiment_records/`; references to the Sinkhorn report were updated. The `docs/` directory is therefore removed without dropping those reports. `.scratch/` was absent locally and on the server.

Server cleanup completed after confirming no training, inference, or evaluation workers were active. The old experiment decoder folders and redundant Base36 phase/diagnostic artifacts were removed; `checkpoints/decoders/` now contains only `base36/`. `checkpoints/archive/` now contains only `base36/` and `baseline_comparison/`. No encoder files were changed. The archive root was restored to read-only mode after reorganization.

- Removed from the old decoder/archive trees: 7,913,021,005 bytes (about 7.37 GiB).
- Retained Base36 checkpoint: 148,245,372 bytes; SHA-256 `25150b8a3dd90bcd6a9c2e81e3690268403dec42249d0966181a0d5f7f5e41f9`.
- Retained unified baseline metrics SHA-256: `5a09f29493f0b90ca623525213691755087b37acb8e9345aeedfba8fc58396e3`.
- Retained locked comparison bundle manifest SHA-256 after path update: `513b577ce1eada350f8112c8b7e9fca1aa81d78287e4ee94d66f2276aa169bb3e`.
- No training or evaluation was started. The tracked documentation move was committed as `10600f9` and pulled on the server before cleanup.
