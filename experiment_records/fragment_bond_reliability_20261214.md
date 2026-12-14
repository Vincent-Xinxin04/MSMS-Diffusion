# Fragment bond supervision and projection reliability

## Why this change

The 2026-12-14 staged run keeps Base36 intact and reports weak fragment guidance: the full-validation audit found projection-presence precision 0.152 and recall 0.326, with pair coverage 0.838. A previous oracle-aligned local audit reported bond F1 around 0.202 and bond-type accuracy around 17.3%. This pattern points to two separable failure modes: local predictions conflate whether a bond exists with which bond order it has, while cumulative projected support measures evidence volume and can become large even when mapping or bond evidence is unreliable.

The current run's detailed results remain in `fragment_pipeline_stage2_stage3_20261214_results.md` and `fragment_stage2_stage3_root_cause_analysis_20261214.md`.

## Changes implemented

### Stage 2: local bonds

- Replace the single five-class cross-entropy objective with two explicit terms.
- Bond presence uses binary BCE-with-logits, where the positive logit is `logsumexp(single,double,triple,aromatic) - no_bond`. Keep the existing positive/negative balancing coefficient at 0.5.
- Bond order uses cross-entropy over the four positive bond classes, only on true-bond pairs.
- The local bond objective is their equal mean, then receives the existing `fragment_local_bond_loss_weight=0.5` in the fragment objective. This avoids doubling its prior scale.
- Log the two losses separately. The local atom-type loss remains `0.0` and does not enter the default objective.
- The inference-only audit now writes the full five-class confusion matrix plus per-class precision and recall for no-bond/single/double/triple/aromatic. It also reports binary bond-presence metrics and a four-class bond-order matrix conditioned on both target and prediction being bonded.

### Stage 3: calibrated projection trust

For each parent-atom pair, compute separate bounded features:

- mapping confidence from the mapped endpoint probabilities;
- conditional local bond-order confidence;
- candidate margin from the best and second-best slot probabilities;
- cross-peak bond-order agreement, using pairwise cosine similarity between independent peak-level projected distributions;
- saturating coverage from the count of contributing peaks.

The trust gate consumes these signals alongside timestep, boundary, base uncertainty, projected-type uncertainty, and base-versus-fragment disagreement. It no longer receives raw cumulative support as its trust feature. When enabled, a bounded factorized calibrated reliability multiplies the correction residual and replaces the raw-support Poisson reliability gate. Raw support remains available as a model input describing evidence volume; it is not treated as calibrated correctness.

The trust module stays opt-in in the general model defaults so existing Base36 and historical checkpoints keep their behavior. The new experiment snapshot explicitly enables it. Its initialization multiplier is one, while the confidence factor attenuates low-confidence evidence from the start.

## Checkpoint inventory and cleanup

No required checkpoint was removed. The server inventory contains Base36, the current Stage 2 and Stage 3 checkpoints, the pretrained encoder pair, and MSAnchor baseline weights. Stage 2 and Stage 3 each have one retained `latest.pt`. `pretrained_rebuild_batch512/best.pt` and `latest.pt` have identical SHA-256 values, but both names are kept because they serve distinct best-model and resume conventions. The empty `fragment_fix/02_stage2` and trust-gate refinement directories contain no model weights; their metadata is retained for provenance.

## Verification performed

- Python compile check and `git diff --check` passed.
- Synthetic Stage 2 loss forward/backward check passed and returned finite presence, type, mapping, and atom-type terms. Atom-type weight was zero in the check.
- Synthetic projection forward/backward check passed; each new confidence tensor was finite, bounded in `[0,1]`, symmetric, and had shape `[batch, atoms, atoms, 1]`.
- Synthetic calibrated correction forward check passed with the new 12-feature gate input.
- The local Windows environment lacks `omegaconf`, so a full config-driven model load was not available locally. Server-side config loading passed in `dexinliu_MSDiffusion`.
- The two-GPU pilot completed 100 Stage-2 batches from Base36. Stage 3 initially stopped on batch 1 because the square-root confidence factor had an infinite derivative at zero. The stage-2 checkpoint was retained; the reliability factor now clamps zero-valued inputs and explicitly gates unsupported pairs back to zero. A Stage-3-only retry launcher reuses that Stage-2 checkpoint, so it does not repeat Stage 2 or overwrite Base36.
- The 100-batch Stage-2 pilot predicts no local bonds on the 100-record audit (presence precision/recall 0/0). On the same records and timestep, the prior fully trained Stage-2 checkpoint has local presence F1 0.265. This is evidence that the pilot checkpoint is undertrained; it cannot be used to judge the split objective's final quality.
- In the 100-record calibrated Stage-3 pilot, positive-support pairs have mean mapping confidence 0.058, mean local bond-order confidence 0.567, mean candidate margin 0.0019, mean cross-peak consistency 0.755, and mean calibrated reliability 0.076. Projected presence precision/recall at the legacy support threshold are 0.193/0.008. The very low candidate margin and mapping confidence dominate the attenuation; cross-peak agreement is comparatively strong. These values motivate measuring the same features on the prior fully trained checkpoint before deciding whether the calibration formula is too conservative.

## New experiment config

`config_snapshots/base36_fragment_bond_reliability_20261214.yaml` is a new snapshot derived from the staged Base36 recipe. It enables the calibrated trust gate and explicitly keeps `fragment_local_atom_type_loss_weight=0.0`; the historical 2026-12-13 snapshot is unchanged.

## Interpretation limits

These changes address concrete measurement and reliability problems; they do not establish that either module will improve Top-k accuracy. The next run should compare the new stage-2 class metrics and stage-3 correction audit against the saved prior run before scaling to a full 885-spectrum test. Keep the Base36 checkpoint and 17/49/66 result as the fixed reference.
