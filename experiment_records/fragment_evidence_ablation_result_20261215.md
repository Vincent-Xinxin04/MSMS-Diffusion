# Fragment-evidence ablation result (2026-12-15)

## Protocol

The same Stage2proj Stage3 control checkpoint was sampled with normal fragment evidence and with `model.fragment_evidence_control=zero`. Both arms used the same first 64 NIST20 third-subset validation spectra, seed 43, common random numbers, connected filtering from the saved config, 100 candidates per spectrum, 32 final-step attempts, and the same evaluator. The model checkpoint was trained with seed 42. The earlier Stage2 projected-supervision generation screen used sampling seed 42, so this ablation is a separately seeded paired comparison. Seed 43 is identical across the two arms and therefore supports a valid within-pair comparison.

The run finished on GPUs 0 and 1 with 64/64 spectra in each arm. MCES was skipped. No weights were changed.

## Exact-molecule results

| Metric | Normal evidence | Zeroed evidence | Paired difference |
|---|---:|---:|---:|
| Top-1 exact | 0/64 | 0/64 | 0 gained, 0 lost |
| Top-5 exact | 3/64 | 3/64 | 0 gained, 0 lost |
| Top-10 exact | 5/64 | 6/64 | 0 gained, 1 lost by normal |
| 100-candidate pool hits | 8/64 | 8/64 | 0 gained, 0 lost |
| Formula consistency | 0.9500 | 0.9469 | +0.0031 normal |

The fragment branch did not add any exact molecule to the candidate pool. Top-1 and Top-5 hit identities were unchanged. Zeroing evidence moved one existing pool hit into the Top-10. Normal evidence had a small formula-consistency advantage.

A completed 20-candidate screen on the same 64 spectra also found identical exact hits in both arms, with Top-1 1/64, Top-5 2/64, Top-10 and pool 4/64. Formula consistency was 0.4234 with normal evidence and 0.4297 with zeroed evidence.

## Decision

Do not increase the current positive edge correction weight and do not promote Stage2 projected-edge supervision. Across the 20- and 100-candidate comparisons, normal fragment evidence has not expanded exact candidate-pool coverage. At 100 candidates, it changed one Top-10 rank in the unfavorable direction while slightly improving formula consistency.

Keep the Base36/Stage2proj control checkpoint unchanged. The next fragment experiment should preserve fragment-level grouping and calibration before projecting evidence into parent edges. Specifically, preserve each peak hypothesis, local fragment graph, and atom-mapping hypothesis as one bundle, score the reliability of the complete bundle, and apply it only when its whole local bond set is supported consistently under one mapping and satisfies parent-atom valence constraints. This tests whether coherent fragment evidence can add true whole-molecule candidates. It changes inference only and leaves reranking deferred.

Promotion requires a paired increase in exact candidate-pool hits on validation. Edge recall, mapping accuracy, or formula consistency alone do not meet that gate. If grouped correction fails the gate, stop spending compute on the current fragment-edge pathway and test on-policy denoising from model-generated reverse states.

## Artifacts

- Paired outputs on the server are under `checkpoints/decoders/fragments/stage2proj/03stage3/evidence_ablation_100cand_20261215/`.
- The 20-candidate paired outputs are under `checkpoints/decoders/fragments/stage2proj/03stage3/evidence_ablation_20cand_20261215/`.
- Reproducible exact-hit analysis is `experiment_records/analyze_fragment_evidence_ablation_20261215.py`.
- Seed 42 was briefly started after a protocol question, then stopped before producing a completed spectrum. Its partial directory is kept separate and is excluded from this result.
