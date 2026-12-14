# Base36 versus gold-fragment oracle — validation diagnostic

## Question

Does the existing Stage 3 projection/corrector improve Base36 generation when the fragment prediction and mapping networks are bypassed and the corrector receives annotation-derived true local fragments and mappings?

## Paired protocol

- Split: first 300 spectra from the NIST20 third-subset validation inputs. The oracle annotation rows must match all 300 inputs by source spectrum ID, InChIKey, formula, and selected peak arrays; any mismatch aborts before inference.
- Base arm: `checkpoints/decoders/base36/checkpoint_epoch36.pt`, `global_only`.
- Oracle arm: `checkpoints/decoders/fragment_reliability/03_stage3_projection_rank_13ep/latest.pt`; this arm retains the trained Base36 and Stage 3 corrector but calls `encode_condition(skip_fragment_encoder=True)` and supplies gold evidence directly to every denoising step.
- Before inference, verify exact equality of `backbone.*`, `global_spectrum_encoder.*`, and edge marginals between the two checkpoints.
- Each spectrum gets 100 candidates, seed 42, common random numbers, 32 final-step attempts, connected-structure filtering, no formula repair, and bond-presence bias 0. MCES is skipped; the other metrics from the normal sample evaluator are retained.
- The two arms run concurrently on the two available GPUs. Outputs and per-spectrum progress are stored under the short path `checkpoints/decoders/fragments/oracle300/`; no `logs/` directory is created.

## Oracle projection and interpretation

Annotation atom indices follow the source molecule atom order, while sampling uses formula-inventory order. The diagnostic uses a deterministic element-preserving index permutation and verifies that the atom inventories match. It extracts true induced bond classes only for atom pairs inside valid, non-precursor annotated mappings of at most 32 atoms. Pairs outside those mappings receive no fragment evidence. Each positive mapped pair contributes at most once per peak; cross-peak support is counted separately. The exact annotated no-bond pair count is reported, but no negative evidence is injected because the current projection/corrector interface represents positive local-bond evidence only.

This deliberately leaks validation labels and provides an upper-bound diagnostic, not a valid benchmark score or deployable inference path. The result includes the normal generated-structure metrics and candidate-pool recall. A gain would show that high-quality evidence can help the existing corrector; it would not by itself establish that the learned fragment network can supply that evidence. No parameter selection or training is based on this diagnostic.

## Execution

Run with `experiment_records/run_fragment_oracle300.sh` after its code commit has been pulled to the server. The runner writes a manifest, arm status files, final metrics, and resumable per-spectrum output. The oracle run uses the validated validation annotation file; the Base36 arm receives no annotation mappings or graph labels.
