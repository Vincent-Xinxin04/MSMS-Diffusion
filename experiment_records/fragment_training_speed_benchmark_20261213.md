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

## Stage-2 synchronized profile and memory/worker checks (2026-12-14)

These checks used the two A800 80-GB GPUs, per-GPU batch 32, BF16, seed 42,
the third-subset annotations and references, and Base36 checkpoint
`checkpoints/decoders/base36/checkpoint_epoch36.pt` (SHA-256
`25150b8a3dd90bcd6a9c2e81e3690268403dec42249d0966181a0d5f7f5e41f9`). The
Base36 checkpoint was loaded with `--initialize-from-base --use-base-encoder`;
it is `global_only`, so using `--resume` would be invalid. The training
references were passed explicitly so the frozen Base36 bond prior matched the
source checkpoint. No persistent training was started; short-run checkpoints
were deleted after measuring, and no log directory was created.

A synchronized three-update profile (four updates total; profiling synchronizes
CUDA and therefore perturbs throughput) reported the following mean times per
profiled update:

| Region | Rank 0 / GPU 0 | Rank 1 / GPU 1 |
|---|---:|---:|
| Data-loader wait | 1.168 s | 0.927 s |
| Batch transfer | <0.003 s | <0.003 s |
| Augmentation/noise | 0.077 s | 0.076 s |
| Model forward + losses | 3.527 s | 4.416 s |
| Backward | 4.491 s | 3.845 s |
| Gradient clip + optimizer | 0.017 s | 0.017 s |

The main cost is the fragment model/loss forward and backward, not optimizer
updates or host-to-device copies. Python profiling also showed thousands of
small BCE/tensor operations, while SciPy assignment was a small part of the
measured CPU self-time. The profile JSON and run configuration are retained in
`checkpoints/benchmarks/fragment_stage2_gpu_profile_20261214_0030/`.

Three 12-update throughput/memory checks were run sequentially from the same
seed and Base36 initialization:

| Setting | Throughput | Peak GPU memory | Observation |
|---|---:|---:|---|
| Default: 16 peaks/chunk, local-bond activation checkpoint on, 4 loader workers/GPU | 7.6580 samples/s | 29.90 GB | Reference short run; mean `L_fragment_raw=12.8148`. |
| Activation checkpoint off, 16 peaks/chunk, 4 workers/GPU | — | OOM at 74.24 GB allocated/used on GPU 0 | Not viable at batch 32; failed while requesting another 3.88 GiB. |
| 32 peaks/chunk, activation checkpoint on, 4 workers/GPU | 7.6343 samples/s | 56.41 GB | No speedup over default; nearly doubles peak memory. Mean `L_fragment_raw=12.8130`. |
| 16 peaks/chunk, activation checkpoint on, 8 workers/GPU | 7.6459 samples/s | 29.90 GB | No measurable speedup; changing worker count rebuilt the shard cache. |

The 16-peaks/chunk, checkpoint-on, 4-workers/GPU setting remains the measured
best. Small loss differences between short runs are not a numerical parity test;
these runs were throughput checks only and did not evaluate test accuracy. The
temporary `.pt` files were removed; run configurations and synchronized profile
summaries remain in their corresponding `checkpoints/benchmarks/fragment_stage2_*`
directories.

At 7.6580 samples/s, a linear estimate for 28,842 training spectra and 12
epochs is about 12.6 h for stage 2. Using the latest pre-existing unprofiled
stage-3 and stage-4 measurements (34.7577 and 7.6808 samples/s), the 12/12/4
epoch plan estimates about 2.8 h for stage 3 and 4.2 h for stage 4, or roughly
19.5 h total. These are throughput extrapolations, not completion guarantees.

The next large, exact-preserving optimization candidate is to avoid materializing
the full *second/final* local-bond tensor in `fragment_pretrain`: after the
existing first local graph pass has produced the message-passing representation,
the fragment loss only scores atom pairs selected by its unchanged Hungarian
assignments. A staged implementation could decode those final selected pairs
directly while retaining the first full pass, then compare logits/losses and
gradients against the current full-tensor path before any training use. The
current `fragment_message_passes=1` means the first full local-bond decode is
still needed for message passing. This optimization has not yet been
implemented.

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

## Invalid final local-bond activation-checkpoint A/B (2026-12-14)

The initial A/B benchmark recorded 7.4% higher throughput with the nominal
"off" arm, but its override used the wrong configuration key:
`model.fragment_local_bond_final_checkpoint`. The implementation reads
`model.fragment_local_bond_final_activation_checkpoint`. The saved run configs
confirm that only the unused key changed, so the experiment did not establish
that the activation-recomputation setting changed. Its throughput and memory
differences are retained as raw observations, not as evidence for disabling
recomputation. The prior claim that these results justified disabling it in
stage 2 is withdrawn. A correctly keyed stage-2 comparison is recorded below.

The original artifacts remain under
`checkpoints/benchmarks/fragment_final_checkpoint_ab_20261214/` and
`checkpoints/benchmarks/fragment_final_checkpoint_ab_20261214_repeat/`;
temporary `.pt`/`.pth` files were removed.

## Sparse local-head computation A/B (2026-12-14)

This two-GPU microbenchmark compared dense local heads against computing local
heads only for spectrum peaks with at least one valid mapping selected by the
same mapping cap and 32-node limit used by the stage-2 loss. The complete
peak-relation graph and spectrum context were computed for every peak in both
arms. Both used seed 42, batch 32/GPU, BF16, the same Base36 parent and
annotations, and final local-bond activation recomputation disabled. The runs
were ordered dense/sparse and then sparse/dense to reduce order bias.

| Arm | Run 1 | Run 2 | Mean throughput | Peak allocated memory | Mean `L_fragment_raw` |
|---|---:|---:|---:|---:|---:|
| Dense local heads | 10.7340 | 10.7675 | 10.7508 samples/s | 50.3283 GB | 12.8147 |
| Sparse local heads | 16.2814 | 15.7085 | 15.9950 samples/s | 16.4222 GB | 12.8163 |

Sparse computation improved measured throughput by 48.8% and reduced peak
allocated memory by 67.4%. The raw local-loss mean differed by 0.0016
(approximately 0.013%); this is a short-run loss comparison, not an accuracy
measurement. BF16 shape changes can slightly perturb mappings and gradients.
The compute path preserves all labelled mappings and losses; it only omits
unlabelled local-head rows. A raw-data scan had estimated that about 73.4% of
peak rows could be skipped; this estimate is approximate because it did not
replay every loader cap and permutation. Both arms disabled final activation
recomputation; the current plan now changes only the sparse-head setting and
leaves activation recomputation at its configured default, so the 48.8% result
is a reference rather than a direct prediction of the full-run speedup.

An attempted batch-64/GPU run was stopped at update 6/12 when physical memory
reached about 79 GB on one GPU. It produced no usable throughput result and
was terminated before OOM. A batch-48/GPU run completed at 15.9030 samples/s
with 25.2762 GB peak allocated memory, no faster than batch 32, so the launcher
keeps batch 32/GPU. Artifacts and partial-run status are under
`checkpoints/benchmarks/fragment_sparse_local_heads_ab_20261214/`.

## Stage-4 final activation recomputation A/B (2026-12-14)

Two 12-update, batch-32/GPU, two-A800 microbenchmarks initialized from the same
retained Base36 checkpoint and kept the Base diffusion and spectrum encoder
frozen, matching the default joint stage. Disabling activation recomputation
only for the final local-bond decode changed throughput from 9.9796 to 10.6755
samples/s (+7.0%) and allocated memory from 29.9099 to 50.3307 GB. The raw
fragment losses were 15.5406 and 15.5394. Both completed without OOM. This
optimization is not enabled in the current plan; final activation
recomputation remains at its configured default. This short benchmark is not an accuracy
test. Artifacts are under
`checkpoints/benchmarks/fragment_stage4_checkpoint_ab_20261214/`.

Using the observed stage-2 sparse rate, the prior stage-3 rate (34.7577
samples/s), and the stage-4 frozen-base rate (10.6755 samples/s), a linear
estimate for 12/12/4 epochs is about 6.0 + 2.8 + 3.0 = 11.8 hours. Actual time
will vary with mapping density, data loading, and any decision to unfreeze
stage-4 base modules.

## Two-GPU rank-balance profile with the active stage-2 defaults (2026-12-14)

To check whether annotation-mapping count causes a persistent DDP straggler,
the active stage-2 setup was profiled for 12 updates: sparse local heads on,
final activation recomputation on, 32 samples/GPU, seed 42, BF16, and the same
Base36 parent and third-subset data. Profile timers synchronize CUDA, so these
measurements are for rank comparison rather than raw throughput estimation.

| Per-update region | Rank 0 / GPU 0 | Rank 1 / GPU 1 |
|---|---:|---:|
| Data-loader wait | 0.2896 s | 0.2108 s |
| Batch transfer | 0.0016 s | 0.0022 s |
| Augmentation/noise | 0.0208 s | 0.0236 s |
| Model forward + loss | 2.0101 s | 2.1878 s |
| Backward | 1.6945 s | 1.5920 s |
| Gradient check/clip + optimizer | 0.0094 s | 0.0097 s |
| **Total measured regions** | **4.0260 s** | **4.0261 s** |

The ranks' mean measured work per update is effectively equal. Rank 1 spends
more time in forward/loss, while rank 0 spends more time in backward; the
differences offset. Loader wait differs by about 0.08 s and is small relative
to the roughly 4.03 s update. Thus the previously observed 2.36x mapping-count
difference in one profiled batch does not justify complexity-aware batch
rebalancing by itself. The 12-step aggregate cannot rule out occasional
outlier batches; per-step rank timings would be needed to establish that.

The instrumented run reported 15.7044 samples/s, peak allocated memory
16.4532 GB, and `L_fragment_raw=12.8141`; synchronization makes the throughput
lower than an unprofiled run. Artifacts, including per-rank timing JSONs and
the summary, are under
`checkpoints/benchmarks/fragment_sparse_load_balance_20261214/`. No training
checkpoint was retained and no formal training was started.

## Correctly keyed stage-2 activation-recomputation A/B (2026-12-14)

The earlier A/B was repeated with the key actually read by the model. Both
settings used sparse local heads, batch 32/GPU, seed 42, BF16, two A800 GPUs,
the same Base36 checkpoint and third-subset training annotations, 12 updates,
four loader workers/GPU, and final local-bond activation recomputation set
explicitly for every run. The order was on/off, then off/on. The runs differed
only in
`model.fragment_local_bond_final_activation_checkpoint`.

| Setting | Run A | Run B | Mean throughput | Mean peak allocated memory | Mean `L_fragment_raw` |
|---|---:|---:|---:|---:|---:|
| Recompute on | 15.6710 | 15.7770 | 15.7240 samples/s | 16.4532 GB | 12.8163 |
| Recompute off | 16.0630 | 15.9489 | 16.0059 samples/s | 16.4222 GB | 12.8159 |

Disabling recomputation was 1.79% faster in this short paired run and did not
materially change allocated memory. The gain is small enough to be within
short-run variability; it does not support the earlier 7.4% claim. Keep the
stage-2 default unchanged until a longer profile confirms a useful gain. This
benchmark checks training speed and loss only, not test accuracy. Its artifacts
and per-run configs are under
`checkpoints/benchmarks/fragment_stage2_sparse_recompute_ab_valid_20261214_retry/`;
the first launch attempt failed before training because of a shell line-break
error, and the completed retry is the authoritative result. No checkpoints
were retained.

## Stage-2 sparse local-bond chunk-size A/B (2026-12-14)

With sparse local heads and the active final activation-recomputation default
enabled, local-bond decode chunk size 16 was compared with 32. Both settings
used batch 32/GPU, seed 42, BF16, the same Base36 checkpoint and annotations,
two A800 GPUs, and 12 updates; order was 16/32, then 32/16.

| Chunk size | Run A | Run B | Mean throughput | Mean peak allocated memory | Mean `L_fragment_raw` |
|---|---:|---:|---:|---:|---:|
| 16 | 15.8687 | 16.0424 | 15.9556 samples/s | 16.4532 GB | 12.8157 |
| 32 | 15.9103 | 15.6270 | 15.7687 samples/s | 16.4532 GB | 12.8138 |

Chunk 32 was 1.17% slower and did not increase allocated memory. Keep chunk 16.
The existing sparse batch-48 run measured 15.9030 samples/s versus about 16.0
at batch 32, while batch 64 was stopped near 79 GB physical memory before
completion. Larger batch or chunk settings therefore have not shown a useful
speed gain under the sparse stage-2 path. The new artifacts are under
`checkpoints/benchmarks/fragment_stage2_sparse_chunk_ab_20261214/`; temporary
model checkpoints were removed.

## Stage-2 Python-profile focus

In the one-update per-rank Python profile from the sparse stage-2 run,
`fragment_relation_loss` accounted for about 0.66 s self CPU time per profiled
update. The profile also counted thousands of `new_tensor`/`torch.tensor`
constructions and about 3,400 SciPy linear-sum-assignment calls per rank for
one batch. This is a small, profiled sample rather than a full-run breakdown,
but it points to repeated Python supervision/target construction as the next
code-level optimization target. Keep the dynamic Hungarian assignment and
loss targets intact while investigating whether static mapping targets can be
cached or batched without changing the training objective.

## Stage-2 relation-target vectorization (2026-12-14)

The stage-2 call now aggregates each sample's ragged relation observations on
the CPU into one padded NumPy array, transfers the resulting targets in a
small number of tensors, then calculates all pairwise BCE terms together. The
candidate/mapping selection, reliability weights, neutral-loss labels,
known-label masks, and per-pair mean reduction are preserved. The
consistency-weighted option continues through the original path; the
vectorized path is enabled only by the `fragment_pretrain` call site. Code was
changed locally, pushed, and pulled by the server at commit `a077f54`.

A synthetic numerical/gradient comparison over 80 ragged relation groups gave
maximum target difference `2.38e-7`, identical displayed loss, and maximum
gradient difference `6.99e-10` against the previous per-pair Torch
calculation.

The two-GPU, 12-update speed runs used the same stage-2 defaults as the
correctly keyed activation-recomputation comparison above: batch 32/GPU, seed
42, BF16, sparse local heads, chunk 16, final activation recomputation on,
third-subset annotations, and the same Base36 parent checkpoint.

| Version | Runs (samples/s) | Mean throughput | Mean peak allocated memory | Mean `L_fragment_raw` |
|---|---|---:|---:|---:|
| Previous per-pair target construction | 15.6710, 15.7770 | 15.7240 samples/s | 16.4532 GB | 12.8163 |
| Vectorized stage-2 targets | 32.7092, 32.9953, 33.6960 | 33.1335 samples/s | 16.4532 GB | 12.8159 |

The short-run throughput increased by 110.7% (2.11x), with unchanged reported
peak allocated memory and nearly identical raw loss. At this observed rate,
12 stage-2 epochs over 28,842 training spectra estimate to about 2.9 hours,
versus about 6.1 hours at the previous rate; full-epoch timing may differ with
data-loader and GPU-sharing variability. These are speed/loss checks, not a
test-accuracy result. The three new runs completed, their temporary model
checkpoints were deleted, and no formal training was started. Artifacts are
under `checkpoints/benchmarks/fragment_stage2_relation_vectorized_ab_20261214/`.
