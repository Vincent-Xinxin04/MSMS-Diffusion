# Fragment training speed benchmark (2026-12-13)

## Purpose and scope

Measure short-run throughput for the three planned fragment-training stages on
both assigned GPUs. This was a bounded speed benchmark only: it was not a
full training run, no validation or test evaluation was run, and the temporary
stage checkpoints were removed after timing.

## Runtime and inputs

- Server project: `/hpc2hdd/home/fye374/LDX/MSMS-Diffusion`
- Conda environment: `dexinliu_MSDiffusion`
- Code revision: `5652e9706cddf72ab60ad20e78e25726090ee2e6`
- GPUs: 0 and 1, NVIDIA A800-SXM4-80GB
- Per-GPU batch: 32; global batch: 64
- DataLoader workers: 4 per rank; prior workers: 8
- Precision: BF16
- Local-bond activation checkpointing: enabled
- Seed: 43
- Limit: 12 updates per stage (768 global samples per stage)
- Config SHA-256: `b308efb32df58ff60869fff638f48f21cb2030cffcf68bc95faca8c4d91cd75a`
- Base36 checkpoint SHA-256: `25150b8a3dd90bcd6a9c2e81e3690268403dec42249d0966181a0d5f7f5e41f9`
- Train annotation SHA-256: `1401d7c30f37c5c7aa618040047d83716e89b4c431a57431ee5e10f3ae93e581`
- Train references SHA-256: `6007eb64de66806f2ab73085904245c0020c59052c0f3274ec725b567e6c6e19`
- Output report: `checkpoints/benchmarks/fragment_speed_20261213_215104/speed_report.tsv`

## Results

| Stage | Updates | Global samples | Samples/s | Seconds/update | Wall seconds | Exit |
|---|---:|---:|---:|---:|---:|---:|
| Fragment supervision (`fragment_pretrain`) | 12 | 768 | 5.6021 | 11.424 | 144.170 | 0 |
| Projection/corrector (`projection_corrector`) | 12 | 768 | 39.8263 | 1.607 | 26.197 | 0 |
| Joint fine-tuning (`joint_finetune`) | 12 | 768 | 5.8203 | 10.996 | 139.231 | 0 |

The timing-based estimate for 28,842 training spectra, global batch 64, and
the planned 12/12/4 epochs is approximately 17.16 hours for stage 2, 2.41
hours for stage 3, and 5.51 hours for stage 4 (about 25.08 hours of training
in total). Stage 2 plus stage 3 is approximately 19.58 hours before the
planned 885-spectrum evaluation. These are linear estimates from only 12
updates per stage; they exclude evaluation and can vary with data-dependent
batch complexity, checkpoint I/O, and shared-GPU load.

## Interpretation and limitations

- Stage 2 and stage 4 are the throughput bottlenecks; stage 3 is much faster
  under its narrower objective.
- The historical 10-batch two-GPU measurement recorded 6.1981 samples/s. The
  current joint-stage measurement is about 6.1% lower, while an earlier
  five-batch measurement was 5.6528 samples/s. Checkpoints, code state, and
  stage objectives differ, so these comparisons do not establish a reliable
  speed regression or improvement.
- No model-quality claim follows from this benchmark.
- Temporary benchmark weights and failed-run debug artifacts were removed.
  The successful benchmark directory retains the timing report, run manifest,
  launch command, and before/after GPU snapshots; it contains no `.pt` files.
- A follow-up compute/memory microbenchmark was run after confirming there were
  no visible compute processes and the user clarified that fluctuating GPU
  utilization readings alone should not prevent use of the assigned GPUs.

## Follow-up compute/memory microbenchmarks (2026-12-13)

These use the same Base36 initialization, seed 43, data, two A800 GPUs,
per-GPU batch 32, BF16, and 12 updates. No evaluation was run and all transient
weights were removed.

| Variant | Local-bond chunk | Checkpointing | Samples/s | Wall seconds | Peak nvidia-smi memory/GPU | Outcome |
|---|---:|---|---:|---:|---:|---|
| Reference | 16 peaks | on | 5.6415 | 144.507 | 34,179 / 34,131 MiB | 12 updates completed |
| Candidate A | 16 peaks | off | N/A | 31.270 | 77,647 MiB | CUDA OOM before a usable timed update; failed allocation 3.88 GiB |
| Candidate B | 32 peaks | on | 5.6510 | 143.659 | 63,443 / 63,395 MiB | 12 updates completed |

Candidate B was only 0.17% faster than the 16-peak reference, within short-run
noise, while using about 29 GiB more GPU memory. Keep the existing 16-peak
chunk with activation checkpointing enabled. Disabling checkpointing at the
current batch size is not viable because it exhausted nearly all 80 GiB per
GPU. The next worthwhile speed work is exact-parity reduction of the remaining
Python-heavy fragment-loss loops; changing batch size, epochs, or the objective
is not justified by these measurements.

Artifacts are retained under:

- `checkpoints/benchmarks/fragment_checkpoint_ab_20261213_221253/`
- `checkpoints/benchmarks/fragment_chunk_ab_20261213_221823/`

Both directories contain their speed reports, manifests, and GPU memory samples
but no `.pt` files. The checkpoint-off failure excerpt is retained as evidence.

## Stage 2/4 Python call profile (2026-12-13)

Ran the existing lightweight Python profiler with both GPUs. For each stage it
used one unprofiled warm-up update followed by one profiled update, batch 32 per
GPU, seed 43, and the same staged config/data. Both stages initialized from the
retained Base36 checkpoint; stage 4 did not have a stage-3 warm-start because
this run was diagnostic only. No evaluation was run, and temporary training
checkpoints were removed. Artifacts:
`checkpoints/benchmarks/fragment_stage_profile_20261213_222843/`.

| Stage/rank | `_candidate_local_bond_loss` calls | Hungarian calls | `_source_graph_descriptor` calls | `Tensor.new_tensor` calls | `torch.tensor` calls |
|---|---:|---:|---:|---:|---:|
| Stage 2, rank 0 | 1,684 | 6,736 | 1,684 | 10,127 | 5,658 |
| Stage 2, rank 1 | 712 | 2,848 | 712 | 4,504 | 2,453 |
| Stage 4, rank 0 | 1,684 | 6,736 | 1,684 | 10,127 | 5,658 |
| Stage 4, rank 1 | 712 | 2,848 | 712 | 4,504 | 2,453 |

The sampled rank-0 batch had 2.36 times as many selected candidate mappings as
rank 1 in both stages. Each selected mapping invokes one local-bond/mapping
loss and four slot-wise Hungarian assignments. The static full-epoch shard
audit from 2026-12-10 found only 2.08% estimated total-load imbalance, so this
profile demonstrates a costly individual global batch, not persistent
whole-epoch shard skew.

`fragment_relation_loss` cumulative Python-profiler time was 12.75 s vs 4.15 s
for stage 2 (rank 0/rank 1), and 10.73 s vs 4.29 s for stage 4. These values
include asynchronous CUDA waits and must not be interpreted as pure Python CPU
time or added across ranks. `Tensor.item()` also appeared as a synchronization
hotspot; caller-level attribution is required before changing it.

### Interpretation

- There is no evidence here of a wrong loss or incorrect model logic. The
  measured hot path is the intended but expensive local-fragment supervision:
  many small per-mapping tensor constructions, local-bond/mapping losses, and
  slot assignments.
- Stage 2 and stage 4 share this exact local-loss bottleneck. Stage 4 adds
  diffusion/projection work; unfreezing Base diffusion or the spectrum encoder
  would add more cost. The prior stage-4 speed benchmark kept both frozen.
- Stage 3 is faster because it deliberately skips local graph matching, local
  bond loss, and relation-pair enumeration; that difference is expected.
- Keep the 32-node coverage, effective batch, and epoch counts unchanged for
  now. The next code optimization should batch-build mapping targets and
  vectorize membership/boundary/descriptor target calculations while retaining
  the same mappings, Hungarian assignments, loss reductions, and gradients.
  Measure loss/gradient parity and two-GPU throughput before adopting it.
- Cost-balancing examples between ranks inside each existing global batch is a
  secondary option if profiling confirms step stragglers across many batches.
  It preserves the global batch set but can change rank-specific random noise,
  so it requires a separate reproducibility/accuracy check.

## Exact-parity fragment-loss batching (2026-12-13)

Two local-loss construction optimizations were applied in code revision
`4a87da8`:

- Membership, boundary, and source-graph descriptor targets are now constructed
  in a padded batch per spectrum/peak instead of issuing separate small tensor
  operations for each mapping.
- SciPy Hungarian assignment remains unchanged and is still solved separately
  for every mapping and slot. The resulting assignments are packed and the
  local bond and atom-mapping losses are evaluated as batched GPU operations.

No mapping selection, precursor filtering, 32-atom limit, loss coefficient,
loss reduction, model layer, inference behavior, or training schedule changed.

Before the throughput run, direct checks compared the new target tensors with
the previous per-map construction on CUDA for parent graph sizes 8, 19, and 64
and mapping sizes 1, 2, 7, and 32. Membership and boundary targets were exactly
equal; source descriptors were equal within `rtol=1e-6, atol=1e-7`. Representative
membership/descriptor loss and gradient checks passed. A second check compared
old and batched Hungarian bond/mapping losses for mapping sizes 1, 2, 3, 7, 16,
31, and 32, with mapping loss weight 0 and 0.5. Loss values and gradients with
respect to local bond logits and mapping logits matched within
`rtol=1e-6, atol=1e-7`.

The same two-A800, seed-43, BF16, per-GPU batch-32, 12-update-per-stage
benchmark was then rerun, using the same config, Base36 initialization,
annotations, and references as the previous benchmark. All three stages
completed successfully; no evaluation was run and the temporary stage
checkpoints were removed.

| Stage | Previous samples/s | Batched samples/s | Change | Batched wall time |
|---|---:|---:|---:|---:|
| Fragment supervision | 5.6021 | 7.0666 | +26.1% | 115.566 s |
| Projection/corrector | 39.8263 | 40.2070 | +1.0% | 26.351 s |
| Joint fine-tuning | 5.8203 | 7.1457 | +22.8% | 114.570 s |

The stage-3 change is within expected short-run noise because its objective
does not use these local losses. Based on the 12-update measurements, estimated
training time for the planned 12/12/4 epochs is about 13.60 hours for stage 2,
2.39 hours for stage 3, and 4.48 hours for stage 4 (about 20.47 hours total),
compared with the earlier estimate of 25.08 hours. These are throughput
estimates, not a model-quality result; longer runs may differ due to data
complexity and shared-GPU load.

Benchmark artifacts are under
`checkpoints/benchmarks/fragment_speed_target_batch_20261213_2250/` and retain
the report, launch script, and GPU snapshots, with no `.pt` checkpoints.

### Follow-up that was not retained

An additional attempt vectorized membership, boundary, descriptor, and formula
loss reductions across mappings. Its synthetic objective-value and gradient
comparison passed, but the next identical 12-update benchmark did not show a
throughput gain: stage 2 measured 5.5858 samples/s, stage 3 35.6822, and stage 4
5.7485. Since even the unchanged stage 3 was substantially slower than its
previous 40.2 samples/s run, this short run is affected by runtime variability;
the auxiliary-loss vectorization is reverted and is not part of the retained
training code. Its temporary checkpoints were removed. Parallelizing the SciPy
Hungarian calls with four Python threads was also rejected: on 6,736 synthetic
32-by-variable-width assignments it returned exactly the same assignments but
took 0.22–0.25 s versus 0.07–0.08 s sequentially.

The retained code is the exact-parity mapping-target and post-Hungarian local
loss batching from `4a87da8`; its first 12-update follow-up measured 7.0666
samples/s in stage 2 and 7.1457 in stage 4. The benchmark run-to-run spread
means that gain should be treated as promising, not guaranteed. The next speed
work should start with per-component synchronized profiling on the current
retained version, rather than further broad vectorization or multithreading.

## Cross-peak supervision batching profile (2026-12-13)

The retained per-peak target/loss batching was further consolidated per
spectrum in revision `b0880d7`. Mappings from all supervised peaks of one
spectrum are packed together for target construction and post-Hungarian local
loss computation. The actual per-map BCE/descriptor/formula loss, peak
marginalization, confidence target, relation supervision, and mapping/peak
ordering remain evaluated with the original reductions. The helper's
cross-peak bond/mapping values and gradients were checked against the original
per-peak helper for multiple peaks and mapping sizes 1–32; they matched within
`rtol=1e-6, atol=1e-7`. A two-update-per-stage, two-GPU run completed in both
stage 2 and stage 4.

The synchronized Python profile on the high-workload rank showed
`fragment_relation_loss` cumulative time falling from 12.34 s to 9.05 s in the
stage-2 profile, with backward time 7.54 s to 6.55 s. In stage 4 it fell from
10.45 s to 9.02 s, with backward 7.60 s to 6.81 s. These are single profiled
updates and include instrumentation/synchronization effects.

The 12-update throughput run measured 5.6047 samples/s (stage 2), 33.2176
(stage 3), and 5.8423 (stage 4). The prior reference run measured 5.6021,
39.8263, and 5.8203, respectively. Since the unchanged stage-3 control was
16.6% slower in this run, raw stage-2/4 throughput is not a clean comparison.
Normalizing their stage-2/4-to-stage-3 throughput ratios suggests about 20%
relative improvement, consistent with the profiles, but this is provisional
and must not be presented as a guaranteed end-to-end training speedup.
Artifacts are under
`checkpoints/benchmarks/fragment_stage_profile_crosspeak_20261213_2315/` and
`checkpoints/benchmarks/fragment_speed_crosspeak_20261213_2320/`; temporary
checkpoints were removed.

## Spectrum-wide auxiliary-loss batching (2026-12-13)

Revision `739f5b2` extends batching across every supervised mapping from all
peaks of a spectrum for membership, boundary, descriptor, and formula losses.
The Hungarian assignments, local bond/mapping losses, per-peak candidate
marginalization, confidence targets, relation targets, mapping priors, and
reduction order remain intact. A CUDA comparison across three peaks and
mapping sizes 1–32 matched per-map objective values, per-peak graph marginal and
confidence losses, and gradients within `rtol=3e-6, atol=3e-7`. The 2-update
stage-2/stage-4 profile runs completed.

On the high-workload rank, the stage-2 profile's `fragment_relation_loss`
cumulative time fell from 9.05 s to 7.04 s and backward from 6.55 s to 5.07 s;
stage 4 fell from 9.02 s to 7.27 s and backward from 6.81 s to 4.89 s. These
are single instrumented updates, not end-to-end epoch measurements.

The identical 12-update-per-stage, two-GPU benchmark measured:

| Stage | Previous reference samples/s | Spectrum-batched samples/s | Raw change |
|---|---:|---:|---:|
| Fragment supervision | 5.6021 | 7.1977 | +28.5% |
| Projection/corrector control | 39.8263 | 34.9976 | -12.1% |
| Joint fine-tuning | 5.8203 | 7.5333 | +29.4% |

Because the unchanged stage-3 control ran 12.1% slower in the new run, the
stage-2/stage-4-to-stage-3 throughput ratios indicate approximately 46% and
47% improvement, respectively, after controlling for run-level GPU variation.
This control-adjusted estimate is suggestive, while the directly observed raw
rates are the measured result. At the raw measured rates, a linear estimate for
the planned 12/12/4 epochs is about 13.36 h for stage 2, 2.75 h for stage 3,
and 4.25 h for stage 4 (20.36 h total), versus the earlier 25.08 h estimate.
The short benchmark may not predict full-run throughput exactly. Artifacts are
under `checkpoints/benchmarks/fragment_speed_allpeak_loss_20261213_2335/` and
retain no `.pt` files.

A repeat of the same 12-update benchmark produced 7.3245 samples/s in stage 2,
35.5754 in stage 3, and 7.4048 in stage 4. Stage-2/4-to-stage-3 ratios again
showed a 42–46% improvement over the original baseline ratios, while raw stage
2/4 speed was 27–31% higher. The repeat supports a real benefit from spectrum-
wide batching, although throughput remains sensitive to GPU run conditions.
Repeat artifacts are under
`checkpoints/benchmarks/fragment_speed_allpeak_repeat_20261213_2340/` with no
`.pt` files.

## Per-batch CPU hot-path reductions (2026-12-13)

Two exact behavior-preserving changes followed the spectrum batching:

- Cache the three candidate-quality settings once per loss call instead of
  resolving them through OmegaConf for every candidate.
- Cache neutral-loss booleans for repeated ordered fragment-formula pairs
  within a spectrum. The underlying formula differences and neutral-loss set
  are unchanged.

Parity checks confirmed candidate-quality values are identical for OmegaConf
and plain-dict configuration values, and cached neutral-loss labels match the
previous membership checks over neutral-loss and ordinary formula pairs.
On the instrumented high-workload rank, candidate-quality cumulative time fell
from about 0.283 s to 0.027 s; the two formula-difference generator loops fell
from 2,275,848 calls each to 95,232 each. Stage-2 `fragment_relation_loss`
cumulative profile time fell from 6.98 s to 5.65 s.

The subsequent 12-update-per-stage run measured 7.4794 samples/s for stage 2,
34.7577 for stage 3, and 7.6808 for stage 4. Relative to the original baseline
rates (5.6021 / 39.8263 / 5.8203), raw stage-2/4 throughput rose by 33.5% and
32.0%. The unchanged stage-3 control was 12.7% slower, so its control-adjusted
stage-2/4-to-stage-3 ratios imply about 53% / 51% improvement; these normalized
figures remain indicative rather than guaranteed. The raw-rate linear estimate
for 12/12/4 epochs is about 12.84 h + 2.77 h + 4.17 h = 19.77 h, versus the
earlier 25.08 h estimate. Artifacts are under
`checkpoints/benchmarks/fragment_stage_profile_cpuopt_20261213_2345/` and
`checkpoints/benchmarks/fragment_speed_cpuopt_20261213_2355/`; no `.pt`
checkpoints were retained.
