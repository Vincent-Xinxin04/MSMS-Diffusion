# Joint fragment mapping screen (2026-12-15)

## Protocol

The control checkpoint was sampled with the joint-fragment-mapping option off and on. The two arms used the first 64 NIST20 third-subset validation spectra, seed 43, common random numbers, 100 candidates per spectrum, 32 final-step attempts, connected filtering, and identical evaluation settings. The same checkpoint was used in both arms, with SHA-256 `ff58af2a40c5529d2907f7155fc6b5785efcc74e8bdc5f23f526aa0a21ed8aaf3`. MCES was skipped. No weights changed. The two arms ran on GPUs 0 and 1.

The new option chooses each active local atom's top mapping, rejects an entire hypothesis when those choices collide, and scales its edge evidence by the mean top-mapping weight across active local atoms. The active-node cutoff is 0.5. This is a bounded, conservative inference intervention. It does not search a beam of alternative injective mappings.

## Results

| Metric | Baseline | Joint mapping |
| --- | ---: | ---: |
| Top-1 exact | 0/64 | 0/64 |
| Top-5 exact | 3/64 | 3/64 |
| Top-10 exact | 5/64 | 5/64 |
| 100-candidate pool hits | 8/64 | 8/64 |
| Formula consistency | 0.9500 | 0.9500 |

The eight pool-hit spectra were the same in both arms, and the first exact-hit rank did not change on any of them. The initial count of 66/6,400 compared SMILES at the same final ranked-row position, so it includes rank-order changes. Aligning the saved raw sampled candidates by input and candidate_index gives 10/6,400 changed decoded SMILES. Four changed the accepted output. Three baseline candidates were rejected for formula inconsistency and became accepted in the joint-mapping arm. One accepted molecule changed to a different accepted molecule. None was exact. The branch was active, though it did not add or remove an exact-molecule hit or change Top-k metrics.

## Decision

Do not enable this setting for production inference and do not spend further compute on the current edgewise fragment-projection path based on this result. The screen tests a greedy injective mapping with mean confidence weighting, so it does not rule out every possible bundle search. The candidate-pool gate remains unmet after several fragment-evidence interventions.

On-policy training must not be treated as an untested next step. The archived `model_rollout_cascade_screen_20261124.json` already records a matched reverse-jump training experiment with 300 updates. Its Top-1/Top-5 validation hits regressed against its matched control, so that version was rejected. A future on-policy proposal would need a materially different objective and a fresh paired screen before using significant compute. Keep the candidate budget fixed at 100 as requested. The next investigation should diagnose which structural errors dominate within the existing 100-candidate runs, then target those errors without expanding the candidate budget. Reranking remains deferred.

## Artifacts

- Server outputs are under `checkpoints/decoders/fragments/stage2proj/03stage3/joint_mapping_ablation_100cand_20261215/`.
- Paired metrics are in `paired_summary.json`.
- Reproduction script is `experiment_records/run_joint_fragment_mapping_screen_20261215.sh`.
