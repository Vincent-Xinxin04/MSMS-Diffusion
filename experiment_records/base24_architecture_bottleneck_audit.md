# Base24 architecture bottleneck audit

Updated: 2026-11-20

This audit combines the paired spectrum-condition intervention, existing Base24 validation records, and the current training/inference implementation. It is a validation-side diagnosis only; no test data is used here.

## What the Base denoiser receives

- The spectrum encoder returns a pooled vector `g_S` and per-peak vectors `h_k` (`src/models/global_spectrum_encoder.py:171-172`).
- In `global_only`, the fragment graph is replaced with zeros (`src/models/diffusion_model.py:183-187`). The graph denoiser always receives `g_S`; `h_k` is consumed only when `spectrum_peak_cross_attention` is enabled (`src/models/diffusion_model.py:369-370`, `src/models/graph_transformer.py:30`). The official Base24 config is `global_only` and freezes the encoder (`experiment_records/config_snapshots/base24_official_global_only.yaml`).
- The encoder's pooled token attends to both the formula token and peak tokens. The Base therefore compresses the spectrum/formula context into one 256-dimensional vector for graph denoising. This is a plausible information bottleneck, but the prior per-peak cross-attention continuation performed worse on validation, so simply enabling that same path again is not justified.

## What the objective optimizes

- `compute_losses` optimizes categorical edge NLL, plus the supervised fragment relation loss only in `cascade_supervised` (`src/train.py:132-193`). Base `L_diff_bond` and bond-presence recall are diagnostics; they are not a separate optimized term (`src/train.py:179-220`).
- Positive bond weighting can change the categorical NLL, but prior 1.5 and high-noise 1.25 screens did not improve exact-match accuracy; the matched 1.25 screen reduced structural similarity. The remaining issue is unlikely to be solved by only increasing one scalar weight.
- In the Base24 continuation log, validation had about 21.76 true bonds/molecule and 20.84 expected bond probability mass, while argmax predicted about 12.16 bonds/molecule (bond recall 0.496). This points to uncertain/distributed edge marginals and graph-level consistency, rather than simply a shortage of total expected bond mass.
- The 100-draw Full Method validation pool contained exact candidates for only 64/876 spectra; the out-of-fold ranker captured 51. Candidate coverage is still a hard ceiling, but it is not a Base-only result and should not be conflated with the Base24 architecture.

## Spectrum-condition evidence

The Base24 paired intervention is recorded in `base24_spectrum_condition_intervention_manifest.json`. On 57 selected validation spectra, clearing or replacing the spectrum did not hurt the generated metrics; the exact-hit counts were only 0, 1, and 2, so those output comparisons are too small to show that missing or wrong spectra are better. In a same-noise denoiser probe, zeroing the spectrum increased edge NLL at t=500, 250, and 50. The model uses spectrum information at denoising time, but that signal did not reliably improve final molecules in this small sample. This argues against removing the encoder and motivates studying how the denoiser turns pooled condition features into graph-wide edge decisions.

## Next controlled model experiment

The run is prepared in `base24_valence_projection_matched_plan.json`, with complete paired configs in `config_snapshots/base24_valence_projection_control.yaml` and `config_snapshots/base24_valence_projection_treatment.yaml`. The pair differs only in `model.base_valence_projection`. Status remains **prepared, not run** until the server is reachable and idle GPUs are confirmed.

Run one matched Base24 continuation that tests the already implemented **differentiable Base valence projection during training**:

1. Start both arms from the same official non-Kekulé Base24 `global_only/latest.pt` checkpoint (SHA-256 `63ee0d3a6742d4469836221d0aa1a205202db889c109be25df8610e65de584a8`) and preserve its optimizer state.
2. Continue both arms from epoch 24 to epoch 28 with the same seed, data, batch size, precision, and optimizer. Set projection weight `0.1` and 3 iterations in both configs; the only differing model setting is `base_valence_projection=false` versus `true`.
3. Save each epoch and compare validation `L_diff`, bond precision/recall, expected bonds, and predicted bonds. This checks for optimization regressions before molecule sampling.
4. If training is stable, sample both epoch-28 checkpoints on the same deterministic 128-spectrum validation subset (subset RNG seed `20261120`), with sampler seed `42`, 10 candidates/spectrum, and 8 final-step attempts. Compare InChIKey Accuracy@1/5/10, validity, formula consistency, Morgan/Tanimoto, and per-spectrum paired intervals.
5. Keep the graph representation fixed to the official Base24 non-Kekulé setup. Do not use the test set. Do not treat a validity gain alone as an accuracy improvement.

This isolates a trainable graph-consistency prior while reusing the encoder and Base24 starting point. If it improves validity but not exact accuracy or similarity, the next model change should be a learned bond-count/valence objective; another positive-class weight sweep or the already-tested per-peak attention variant is lower priority.
