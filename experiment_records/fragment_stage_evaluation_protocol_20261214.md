# Fragment stage diagnostics and evaluation protocol

This protocol is attached to `run_fragment_staged_training.sh`. It covers only
stage 2 (`fragment_pretrain`, 12 epochs) and stage 3 (`projection_corrector`,
12 additional epochs). Stage 4 joint finetuning is not launched automatically.

## Per-epoch records

Each stage writes `epoch_metrics.jsonl` inside its own stage directory. The
file records the stage and epoch, optimizer step, per-sample training metrics,
and the existing throughput, memory, and BF16-retry summaries. It does not
consume a validation split.

Fragment supervision reports the aggregate objective and its diagnostic
components: graph marginal, membership, descriptor, local bond, formula,
boundary, confidence, relation, mapping, and peak-presence losses. It also
records supervised spectra, peaks, and mapping counts per training spectrum.
These component losses are diagnostic views of terms already computed by the
objective; they are not an additive decomposition of the marginal graph loss. Existing
mapping-collision, unmatched-mapping, local-bond probability, confidence,
support, and projection metrics remain available.

## Fixed phase-start and phase-end diagnostics

At the beginning and end of each stage, run an eight-batch-per-rank,
no-gradient diagnostic using the same deterministic stream from the training
annotations. With two GPUs and batch size 32 per GPU, this covers up to 512
spectra per pass. The data iterator is separate from the optimizer's training
loader; its RNG state is restored afterward. The same annotation source,
epoch-zero ordering, diagnostic seed rule, and batch limit are used for the
start/end comparison and across both stages.

Results are saved in `stage_diagnostics.json`. This is a fit/learning
diagnostic on the training split, not a held-out validation estimate. Compare
phase-start and phase-end component losses and coverage; do not infer success
from a single aggregate loss.

## Stage 3 end-to-end evaluation

After stage 3, sample both the preserved Base36 checkpoint and the stage-3
checkpoint concurrently, one per GPU, on the same 885 test spectra. Both arms
use seed 42, 100 candidates per spectrum, 32 final-step attempts, connectivity
filtering, zero bond-presence bias, no formula-guided repair, and the cached
single-condition encoding path. MCES is skipped for this pass; the remaining
project metrics are calculated. The outputs and their progress files are kept
under the experiment's `03_test_evaluation/` directory.

`paired_candidate_audit.py` produces `paired_accuracy_vs_base36.json`,
including Top-1/5/10/100 hit counts, per-spectrum gains and losses, and metric
deltas. It also checks the live regenerated Base36 control against the recorded
17/49/66 result; a mismatch is reported separately and prevents silently
calling the fragment comparison an exact historical reproduction. The sampler
now reports `candidate_pool_oracle_hits` and its
`candidate_pool_oracle_accuracy` explicitly; the existing
`candidate_exact_match` remains the fraction of all generated candidates
that exactly match a reference.

## Interpretation

- Stage 2 is learning when its direct supervised losses improve from phase
  start to phase end without annotation/mapping coverage collapsing. Top-k
  generation accuracy is not a stage-2 gate because the correction module is
  frozen in that stage.
- Stage 3 is learning when projection losses and calibrated presence
  diagnostics improve while diffusion loss remains controlled. Its final
  utility is judged by the paired test result and candidate-pool oracle.
- If pool oracle rises but Top-k does not, the remaining bottleneck is
  candidate ordering. If pool oracle falls, investigate evidence projection
  and correction before considering a reranker.
- Test results are internal comparisons because this test set has been used
  during prior model development.
