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
- A controlled activation-checkpoint on/off comparison remains pending. At the
  time of the follow-up check both GPUs had fluctuating external utilization,
  so no competing benchmark was started.
