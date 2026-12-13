# Fragment stage diagnostics and evaluation protocol

This protocol covers stage 2 (`fragment_pretrain`, 12 epochs) and stage 3
(`projection_corrector`, 12 additional epochs). Stage 4 joint fine-tuning is
not launched automatically.

## Per-epoch records

Each stage writes `epoch_metrics.jsonl` inside its own stage directory. The
file records the stage and epoch, optimizer step, per-sample training metrics,
and throughput, memory, and BF16-retry summaries. Training does not use the
validation split for checkpoint selection. Fragment supervision reports the
aggregate objective and diagnostic components: graph marginal, membership,
descriptor, local bond, formula, boundary, confidence, relation, mapping, and
peak-presence losses. It also records supervised spectra, peaks, and mapping
counts per training spectrum. These components are diagnostic views of terms
already computed by the objective; they are not an additive decomposition of
the marginal graph loss.

## Fixed phase-start and phase-end training diagnostics

At the beginning and end of each stage, run an eight-batch-per-rank,
no-gradient diagnostic using the same deterministic stream from annotated
training records. With two GPUs and batch size 32 per GPU, this covers up to
512 spectra per pass. The iterator is separate from the optimizer's training
loader; its RNG state is restored afterward. The same annotation source,
epoch-zero ordering, diagnostic seed rule, and batch limit are used for the
start/end comparison and across both stages.

Results are saved in `stage_diagnostics.json`. These are training-fit
diagnostics, not held-out validation estimates. Compare phase-start and
phase-end component losses and annotation coverage; do not infer success from
one aggregate loss.

## Overfit diagnostic

After both training stages finish, run `src.diagnose_fragment_checkpoint` on
the stage-2 and stage-3 checkpoints using the existing validation annotations.
Use the same fixed seed, up to eight batches per rank, batch size 32 per GPU,
and both available GPUs. This pass has no gradients and does not select a
checkpoint or tune parameters. Compare each stage's validation losses and
coverage with its fixed train diagnostic. Falling train loss alongside rising
validation loss or collapsing validation annotation coverage indicates
overfitting. If train and validation losses remain similarly high, the stage
likely has not learned enough. Run this diagnostic after training so it does
not slow the training job. Invoke it with `PYTHONNOUSERSITE=1` in the
`dexinliu_MSDiffusion` environment, because the host user's NumPy can shadow
the environment's compatible NumPy/SciPy versions.

## Stage-3 end-to-end evaluation

After stage 3, sample only the stage-3 checkpoint on the 885 test spectra. Do
not regenerate Base36 candidates. Use seed 42, 100 candidates per spectrum,
32 final-step attempts, connectivity filtering, zero bond-presence bias, no
formula-guided repair, and the cached single-condition encoding path. Skip
MCES for this pass and calculate the remaining project metrics. Compare
aggregate Top-1/5/10 hit counts with saved historical Base36 17/49/66 and
FRIGID 85/107/119. The sampler reports `candidate_pool_oracle_hits` and
`candidate_pool_oracle_accuracy` to distinguish candidate recall from final
ranking. Keep outputs and progress files under `03_test_evaluation/`.

## Interpretation

- Stage 2 is learning when its direct supervision losses improve from phase
  start to phase end without annotation/mapping coverage collapsing. Top-k
  generation accuracy is not a stage-2 gate because the correction module is
  frozen in that stage.
- Stage 3 is learning when projection losses and calibrated presence
  diagnostics improve while diffusion loss remains controlled. Check
  overfitting using the held-out validation diagnostic; judge test utility
  using final Top-k and candidate-pool oracle.
- If pool oracle rises but Top-k does not, the remaining bottleneck is
  candidate ordering. If pool oracle falls, investigate evidence projection
  and correction before considering a reranker.
- Test results are internal comparisons because this test set has been used
  during prior model development.
