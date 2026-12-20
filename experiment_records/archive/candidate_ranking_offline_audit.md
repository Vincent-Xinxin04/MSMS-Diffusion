# Candidate-ranking offline audit

This audit reuses completed validation artifacts only. It performed no training, sampling, or test-set tuning.

## 100-draw candidate pool

Source: `checkpoints/goal_accuracy_diagnostics_20261119/candidate_budget_100_n876/candidate_budget_curve_results.json` and its `run_manifest.json`.

- The strict connected and formula-matched pool contains the reference InChIKey for 64/876 spectra (7.31%). This is the pool's Top-k oracle ceiling if the true structure can be ranked first whenever present.
- Frequency ranking reaches Accuracy@1/5/10 of 1.60%/4.57%/5.48% (14/40/48 hits).
- Five-fold OOF fusion selected for Top-1 chose `alpha=0` in every fold, so adding the model fit score did not improve Top-1 over frequency ranking.
- A separate five-fold OOF fusion selected for Top-10 chose alphas `[0.25, 0.25, 1.0, 0.25, 0.25]`. It reached Accuracy@1/5/10 of 1.48%/4.91%/5.82% (13/43/51 hits). It gains three Top-10 hits but loses one Top-1 hit against frequency-only ranking.
- Ranking by model fit score alone reaches Accuracy@1/5/10 of 1.60%/4.22%/5.37%, below frequency ranking at Top-5 and Top-10.
- These validation results show both headroom and a clear Top-1 ranking bottleneck: 64 spectra have the reference in the generated pool, while the current Top-1 selects it for 14. The 64 figure is an oracle upper bound, not an achievable measured result.

## Fragment-evidence reranking

Sources:

- `checkpoints/fullmethod_evidence_rerank_seed42_quick200/evidence_ranking_cv.json`
- `checkpoints/fullmethod_finalattempts32_seed42_quick200/evidence_ranking_cv.json`

Both are five-fold OOF reranking audits on paired 200-spectrum validation subsets with 10 generated candidates per spectrum. Adding the saved fragment support mean, support coverage, or bond-type evidence score did not change the exact-match hit counts. In the 8-attempt run, current and OOF rankings were 0/200 at Top-1 and 3/200 at Top-5/Top-10; the 32-attempt run had the same exact-hit counts. The 32-attempt run had higher Morgan@10, but evidence reranking itself did not add hits. Do not rerun these audits on the same saved candidates.

## Score-calibration caveat for future multi-chunk sampling

In `src/sample.py`, the saved `ranking_score` is the candidate graph's mean selected-edge log probability, standardized across the candidates in the current inference batch. Standardization preserves ordering within one batch, but the 100-draw validation pool was generated as five separate 20-candidate chunks. The saved scores therefore contain only chunk-relative scale; the raw fit score was not saved and cannot be recovered from those old progress files. The existing OOF fusion is valid for its recorded protocol, but it cannot establish whether cross-chunk ranking would improve with unstandardized likelihood scores.

For future candidate-budget runs, save both raw mean log probability and the within-batch standardized score. Keep the raw score for merging candidates across chunks, then fit and assess any ranker on validation folds before a single final test evaluation.

## Decision

Do not spend more time on the current hand-tuned fragment-evidence reranker. The immediate research target is a Top-1 ranker trained on training-split candidate/structure supervision, with validation-only model selection. Preserve the completed 100-draw pool and use its 64/876 oracle count to distinguish candidate-generation coverage from ranking quality.

## Implementation follow-up (2026-12-11)

The score-calibration caveat above applies to the archived 100-draw files analyzed here. Git history shows that commit `e58e2ce` (2026-11-25) added `raw_fit_score` to new sampler outputs. Current `src.sample` saves both:

- `raw_fit_score`: mean selected-edge log probability before per-batch normalization.
- `ranking_score`: that fit score standardized across the current sampling batch.

The active Base36 fragment experiment's new candidate files should therefore retain raw scores for offline analysis. This does not recover raw scores in older files, and raw scores should still be checked/calibrated before comparing candidates produced by different model checkpoints or sampling batches.
