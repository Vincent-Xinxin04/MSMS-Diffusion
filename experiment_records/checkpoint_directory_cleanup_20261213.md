# Checkpoint and documentation cleanup (2026-12-13)

## Corrected retention requirement

Retain all pretrained and fine-tuned encoder weights, plus every available Base36 stage checkpoint (Base24, attention through epoch 30, frozen epoch 32, and joint epoch 36). Keep the baseline comparison bundle and experiment records. The 2026-12-13 cleanup mistakenly treated epoch36 as the only Base36 weight to retain and removed the earlier phase checkpoints. No further checkpoint deletion is authorized by this record.

## Directory cleanup

The three Markdown experiment reports formerly under `docs/experiments/` were moved unchanged into `experiment_records/`; references to the Sinkhorn report were updated. The `docs/` directory is therefore removed without dropping those reports. `.scratch/` was absent locally and on the server.

The server cleanup completed after confirming no training, inference, or evaluation workers were active. The old experiment decoder folders and Base36 phase artifacts were removed by mistake. `checkpoints/decoders/` now contains only the final epoch36 model at `base36/`; `checkpoints/archive/` contains a compact final-model archive and `baseline_comparison/`. Encoder files were not modified by that cleanup.

- Removed from the old decoder/archive trees: 7,913,021,005 bytes (about 7.37 GiB).
- Retained Base36 checkpoint: 148,245,372 bytes; SHA-256 `25150b8a3dd90bcd6a9c2e81e3690268403dec42249d0966181a0d5f7f5e41f9`.
- Retained unified baseline metrics SHA-256: `5a09f29493f0b90ca623525213691755087b37acb8e9345aeedfba8fc58396e3`.
- Retained locked comparison bundle manifest SHA-256 after path update: `513b577ce1eada350f8112c8b7e9fca1aa81d78287e4ee94d66f2276aa169bb3e`.
- No training or evaluation was started. The tracked documentation move was committed as `10600f9` and pulled on the server before cleanup.

## Recovery check and surviving strategy records

After the retention requirement was clarified, read-only checks found no Base36 phase checkpoints in the project, other accessible copies under the user's `LDX` project tree, the user recycle area, or visible snapshot directories. The server uses GPFS; no snapshot/recovery utility is installed in the session. Recovery from a GPFS administrative snapshot would require the cluster administrator. The current Base36 epoch36 checkpoint and rebuilt pretrained encoder `best.pt`/`latest.pt` remain intact. The older `checkpoints/encoders/pretrained/` directory contains its training config and manifest but no weight file; the recorded historical `fullencoder_v4` weight SHA-256 is `f66b8a426654d66415b111b2e5e0bd1cb5b87c455220c6cc890d1b894566e3a`.

Training strategy and phase checkpoint hashes remain in Git-tracked records: `base24_non_kekule_projection_seed42_test100_manifest.json` plus its config snapshot for Base24; `base24_gated_peak_attention_seed42_manifest.json` for epoch24→30; and `base24_attention_freeze8_unfreeze4_seed42_manifest.json` for frozen epoch30→32 and joint epoch32→36. The latter records historical source commit `9669710842263cdd38e05833643512ddae327887`, stage checkpoint hashes, learning rates, freeze state, effective/per-GPU batch, precision, optimizer resets, and test protocol. Raw server YAMLs for some intermediate stages were in the deleted archive, so manifests and the historical source commit are the remaining sources for reconstructing their settings.
