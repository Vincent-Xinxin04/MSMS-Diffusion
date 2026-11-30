# Base24 architecture bottleneck audit

Updated: 2026-11-20

This audit combines the paired spectrum-condition intervention, existing Base24 validation records, and the current training/inference implementation. It is a validation-side diagnosis only; no test data is used here.

## End-to-end training and inference dataflow (2026-11-30)

### From encoder pretraining to the Base36 checkpoint

1. `src/train_global_spectrum_encoder.py` trains the shared spectrum encoder on the full initial train split and selects weights by validation retrieval metrics. For each spectrum/formula it returns a pooled spectrum representation `g_S` and per-peak representations `h_k`; its auxiliary retrieval, peak, masking, and metadata objectives belong to encoder pretraining, not decoder supervision.
2. `src/reproduce_base36.py` orchestrates the four recorded decoder stages and writes only below the caller-provided experiment directory. The decoder receives the one-third raw train/validation split plus molecular reference tables; Base24 does not require fragment annotation records.
3. In `src/train.py`, each training graph has fixed atom nodes `X`, clean parent adjacency `A`, and spectrum `S`. The categorical diffusion process corrupts `A` into noisy edges `E_t`; the graph transformer predicts clean bond-class distributions conditioned on noisy edges, atom nodes, formula/global spectrum `g_S`, and timestep. Base24 optimizes masked categorical edge NLL, with its configured differentiable valence projection inside the probability path. `L_diff_bond`, bond recall, and related values are diagnostics, not extra loss terms by themselves.
4. The attention continuation adds zero-initialized gated cross-attention from graph nodes to per-peak `h_k`; the encoder remains frozen through total epoch32. The final four epochs unfreeze it and use separate decoder/encoder learning rates through epoch36. The directly audited current run and its discrepancies are recorded in `base36_rebuild_batch512_20261129.md`.

### Fragment branch and correction

With `cascade_supervised`, `src/models/fragment_relation_encoder.py` turns each peak's alternative annotated fragment candidates into soft local slots: atom/activity/boundary states, local bond distributions, inter-peak relations, and top-k local-to-parent atom mappings. It projects weighted slot/mapping evidence into parent-atom and parent-edge `edge_support` / `edge_evidence`. `src/models/diffusion_model.py` feeds that evidence plus the Base edge distribution, node features, boundary features, and timestep to a zero-output-initialized correction MLP. Its current global strength is `lambda0 * (1-t)^gamma`; a fixed encoded fragment representation is reused throughout a reverse chain, while the correction strength changes with `t`.

`src/train.py::compute_losses` always scores the parent-edge diffusion objective. Only `cascade_supervised` adds the fragment relation/mapping/peak-presence/projected-edge auxiliary losses, with configurable weights. Training-only annotations are not passed to inference. The label audit in `fragment_supervision_architecture_review_20261124.json` is important: candidate fragments are unverified source-subgraph hypotheses, not experimentally confirmed product-ion structures; unannotated peaks are unknown, and multiple candidates must remain ambiguous. Therefore a next evidence-asynchrony experiment should be a time-conditioned *trust/fusion* change over the already encoded evidence, not repeated per-step fragment re-encoding or hard selection of one candidate. Gate it first with paired teacher-forced `fixed vs corrected` error fixes/harm, edge NLL, and support calibration at high/mid/low noise. The rejected `correction_error_focus_weight=0.2` result is evidence against simply increasing correction magnitude.

### Sampling, ranking, and scoring

At inference, `src/sample.py` creates atom nodes from the supplied molecular formula, encodes spectrum/formula and any enabled fragment evidence once, samples an initial bond matrix from the learned edge marginal, then runs the reverse categorical graph-diffusion chain. It decodes final edge graphs into RDKit molecules, optionally tries terminal alternatives until they meet configured chemistry/formula/connectivity checks, and serializes accepted molecules as SMILES. SMILES is the interchange format; the generated object is an atom/bond graph, not an autoregressively generated SMILES string. The default candidate score is the graph's selected-edge fit score; duplicate structures are collapsed by InChIKey before final ranks. The evaluator measures full InChIKey exact match and molecular metrics from ranked candidates.

The learned ranker is a distinct post-generation stage: it can change ordering but cannot add a missing correct graph to the candidate pool. Existing 100-candidate validation analysis found 64/876 exact structures in the pool, so generation coverage and ranking must be reported separately. The prior global-only ranker test had all fragment feature columns equal to zero and regressed test Top1; future fragment-aware ranking must be trained only on current generator candidates and proven on grouped OOF plus independent validation before one locked test comparison.

### Consequence for the next experiments

First select/optimize a Base36 checkpoint using validation only. Then fix that exact Base36 SHA as the parent for fragment experiments. Run a minimal ambiguity-aware fragment-supervision control before changing evidence fusion; evaluate asynchronous timestep trust as one isolated treatment, and advance to full candidate generation only if teacher-forced fixes exceed harms and validation generation improves. Train a candidate reranker only after candidate coverage and nonzero fragment evidence are available. Keep official baseline inference and any project-specific baseline fine-tuning as separate result rows.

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

## Next controlled model experiment (historical plan from 2026-11-20)

The run is prepared in `base24_valence_projection_matched_plan.json`, with complete paired configs in `config_snapshots/base24_valence_projection_control.yaml` and `config_snapshots/base24_valence_projection_treatment.yaml`. The pair differs only in `model.base_valence_projection`. Status remains **prepared, not run** until the server is reachable and idle GPUs are confirmed.

Run one matched Base24 continuation that tests the already implemented **differentiable Base valence projection during training**:

1. Start both arms from the same official non-Kekulé Base24 `global_only/latest.pt` checkpoint (SHA-256 `63ee0d3a6742d4469836221d0aa1a205202db889c109be25df8610e65de584a8`) and preserve its optimizer state.
2. Continue both arms from epoch 24 to epoch 28 with the same seed, data, batch size, precision, and optimizer. Set projection weight `0.1` and 3 iterations in both configs; the only differing model setting is `base_valence_projection=false` versus `true`.
3. Save each epoch and compare validation `L_diff`, bond precision/recall, expected bonds, and predicted bonds. This checks for optimization regressions before molecule sampling.
4. If training is stable, sample both epoch-28 checkpoints on the same deterministic 128-spectrum validation subset (subset RNG seed `20261120`), with sampler seed `42`, 10 candidates/spectrum, and 8 final-step attempts. Compare InChIKey Accuracy@1/5/10, validity, formula consistency, Morgan/Tanimoto, and per-spectrum paired intervals.
5. Keep the graph representation fixed to the official Base24 non-Kekulé setup. Do not use the test set. Do not treat a validity gain alone as an accuracy improvement.

This isolates a trainable graph-consistency prior while reusing the encoder and Base24 starting point. If it improves validity but not exact accuracy or similarity, the next model change should be a learned bond-count/valence objective; another positive-class weight sweep or the already-tested per-peak attention variant is lower priority.
