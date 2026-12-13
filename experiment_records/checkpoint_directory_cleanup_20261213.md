# Checkpoint and documentation cleanup (2026-12-13)

## Retention policy

- Keep the immutable Base36 epoch-36 checkpoint with SHA-256 `25150b8a3dd90bcd6a9c2e81e3690268403dec42249d0966181a0d5f7f5e41f9` as the sole retained decoder model.
- Keep the locked Base36/baseline comparison bundle under `checkpoints/archive/base36_unified_lock_20261212/`; it contains the common 885-spectrum inputs/references, baseline predictions, metrics, and its lock manifest.
- Preserve experiment descriptions and results in `experiment_records/`.
- Remove non-Base36 decoder checkpoints and intermediate/duplicate Base36 phase weights only after verifying the retained epoch-36 checkpoint and test result.
- Do not remove encoder checkpoints.

## Directory cleanup

The three Markdown experiment reports formerly under `docs/experiments/` were moved unchanged into `experiment_records/`; references to the Sinkhorn report were updated. The `docs/` directory is therefore removed without dropping those reports. `.scratch/` was absent locally and on the server.

Server cleanup is pending. Before deletion, verify no training, inference, or evaluation workers are active; verify the retained checkpoint SHA-256; then record the removed decoder directories, bytes removed, and retained checkpoint/result hashes here.
