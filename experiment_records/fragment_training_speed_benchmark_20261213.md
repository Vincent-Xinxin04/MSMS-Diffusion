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
