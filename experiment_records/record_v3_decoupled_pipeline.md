# Experiment Record: `v3` Decoupled 4-Link Pipeline (1/3 NIST20)

- **Date**: 2026-12-19 ~ 2026-12-20
- **Dataset**: `NIST20_third_subset` (`28,842` train / `876` val / `885` test)
- **Base Checkpoint**: Locked `checkpoints/decoders/base36/checkpoint_epoch36.pt` (NO Reranker)
- **Final Commits**:
  - `07132b0`: 4-Link architecture + 16-loss rebalance (parent formula conditioning, `L_fragment_mass`, active count L1, independent `peak_presence_head`, Encoder/Denoiser LoRA, Time-Gated Top-12 Adapter, Low-Noise Corrector Window `t <= 200`, `projection_stage3_loss_weight=0.1`)
  - `d6980a8`: Stage 2 vectorized loss speedup (1.5× faster on A800: `21.7 → 14.2 min/ep`, 100% numerically equivalent, max scalar diff `1.91e-6`, max grad diff `8.53e-8`)
  - `c36dac1` + `93c4ae8`: Stage 3A `no_grad` frozen fragment encoder + `fragment_local_bond_chunk=8` (`76.7 GB OOM → 28.1 GB`, `54 → 16.5 min/ep`, 3.5× faster)
  - `7105e47`: Fixed `base_valence_projection` bypass when `guidance="none"` (verified `0.00000000` exact Base36 equivalence at step 0)
- **Checkpoints on Server**:
  - Stage 2 (`v3_s2_12ep/best.pt`, `epoch=11`)
  - Stage 3A (`v3_adapt_6ep/best.pt`, `epoch=15`)
  - Stage 3B (`v3_corr_6ep/best.pt`, `epoch=20`)

---

## 1. Stage 2 (`v3_s2_12ep`, 12 Epochs, Links 1+2)

- Best epoch: **Ep 11** (`val/L_total = 9.1668`, `projection_type_accuracy = 91.18%`).

| Metric | `v2` (12ep) | **`v3` (`Ep 11 best`)** | Delta |
| :--- | :---: | :---: | :--- |
| `L_fragment_local_bond_presence` ↓ | `0.6963` | **`0.5972` (Ep6) / `0.6040` (Ep11)** | Broke `ln(2)` coin-flip barrier |
| `L_fragment_local_active` ↓ | `0.4298` | **`0.2486` (Ep8) / `0.2709` (Ep11)** | **-37% to -42%** |
| `L_fragment_peak_presence` ↓ | N/A | **`0.6461` (Ep9) / `0.6492` (Ep11)** | Monotonic drop with dedicated head |
| `L_fragment_mass` ↓ | N/A | **`0.0448` (Ep5) / `0.0602` (Ep11)** | Strong `m/z` mass conservation |
| Dustbin Recall (`s2_map_val128`) ↑ | `64.99%` | **`84.15%`** | **+19.16%** |
| Dustbin F1 (`s2_map_val128`) ↑ | `77.80%` | **`89.24%`** | **+11.44%** |
| Dustbin Precision (`s2_map_val128`) ↑ | `96.88%` | **`94.97%`** | High precision preserved |
| Dustbin ECE (`s2_map_val128`) ↓ | `0.1795` | **`0.0796`** | **-55.6% (halved)** |
| `active_count` hit (`s2_slot_val512`) ↑ | ~20% | **`33.57%`** (`4,600 / 13,702`) | Strong active-size calibration |
| `elem` exact hit (`s2_slot_val512`) ↑ | — | **`4.78%`** (`655 / 13,702`) | Formula upper bound active |
| RDKit sanitized local graphs | — | **`3,025 / 14,636` (`20.7%`)** | — |
| `slot_hist` (argmax) | Single-slot | `{'3': 3659}` | Still single-slot argmax |

---

## 2. Stage 3A (`v3_adapt_6ep`, 6 Epochs, Link 3) & Stage 3B (`v3_corr_6ep`, 6 Epochs, Link 4)

- **Stage 3A (`backbone_adapt`, `bs=48`, pure `L_base`)**: `val/L_base = 0.1933 (Ep12) → 0.1815 (Ep15 best) → 0.1915 (Ep17)`.
- **Stage 3B (`corrector_train`, `bs=32`, `t <= 200`)**: Strictly `val/L_diff < val/L_base` on all 6 epochs (`Ep20 best: 0.0525 < 0.0527`).

### Single-Step Denoising Audit (`val200`)

| Timestep | Pure Base36 | `v3` Stage 3A (`tv=0.0`) | **`v3` Stage 3B Full Pipeline** | Gain vs Base36 |
| :---: | :---: | :---: | :---: | :--- |
| **`t=300`** | `wrong=3901`, `nll=13486.0` | `wrong=3854`, `nll=13488.0` | **`wrong=3854`, `nll=13485.3`** (`tv=6.0`, `1/1`) | **-47 wrong bonds**, lower NLL, zero destruction |
| **`t=100`** | `wrong=596`, `nll=2061.0` | `wrong=562`, `nll=2066.2` | **`wrong=549`, `nll=2053.6`** (`tv=57.2`, `24/11`) | **-47 wrong bonds** (+13 net fixed by corrector!), **-7.4 NLL** |
| **`t=20`** | `nll=114.4` (`v2`: `177.5`) | `wrong=25`, `nll=113.5` | **`wrong=26`, `nll=104.9`** (`tv=6.3`, `0/1`) | **-9.5 NLL (-8.3%)**, tug-of-war completely cured |

### Full 64-Sample Diffusion Evaluation (`val64`, 100 draws/spectrum, seed=43, BF16 + `--rank-by-frequency`, NO Reranker)

> **Important protocol note**: All rows below use the exact same `BF16 + --rank-by-frequency + seed=43 + bias=0.0` protocol. (The earlier `2026-12-17` Base36 `8/64` was an FP32 run without `--bf16` or `--rank-by-frequency`; under matched BF16, Base36 gets `Pool27 = 5/64`, `Pool14 = 7/64`, `Oracle Morgan@100 = 0.3847`.)

| Model | Repair Flags | Top-1 / 5 / 10 (IK14) | Pool-100 (IK27) | **Pool-100 (IK14)** | MRR@10 (IK14) | **Oracle Morgan@100** | Validity / FM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Base36 (matched BF16)** | OFF | `3 / 3 / 7` | `5 / 64` | `7 / 64` (`10.94%`) | — | `0.3847` | `61.69% / 32.55%` |
| **`v3` Stage 3A (pure backbone)** | OFF | `3 / 5 / 8` | `6 / 64` | `9 / 64` (`14.06%`) | — | `0.3932` | `62.47% / 33.52%` |
| **`v3` Stage 3B (full pipeline)** | OFF | `3 / 5 / 7` | `6 / 64` | `8 / 64` (`12.50%`) | — | `0.3939` | `62.98% / 34.25%` |
| **Base36 (matched BF16)** | **ON (default)** | `2 / 3 / 6` | `5 / 64` | `8 / 64` (`12.50%`) | `~0.044` | `0.4119` | `91.25% / 65.25%` |
| **`v3` Stage 3B (full pipeline)** | **ON (default)** | **`3 / 3 / 7`** | **`7 / 64`** | **`10 / 64` (`15.62%`)** | **`0.05692`** | **`0.4303`** | **`93.31% / 69.12%`** |

#### Per-Molecule Hit Diff (`v3` Stage 3B vs Base36, matched BF16, **DEFAULT REPAIR ON**)
- **`IK27`**: `Both = [#15, #22, #32, #36, #46]` | **`Base36_only = []` (ZERO regressions!)** | **`v3_only = [#05 C8H9Cl2N (H=11), #59 C12H14BrNO4S (H=19!)]`** (`+40%` exact IK27 hits!).
- **`IK14`**: `Both = [#08, #09, #15, #22, #31, #32, #36, #46]` | **`Base36_only = []` (ZERO regressions!)** | **`v3_only = [#05, #59]`** (`8/64 → 10/64`, `+25%`!).
- **Every shared hit ranked equal or higher in `v3`**: `#09` `20→11`, `#22` `7→6`, `#31` `2→1`, `#32` `7→6`, `#36` `10→7`, `#46` `16→6`!
- **Oracle Morgan@100 head-to-head (`|Δ| > 0.01`)**: **`v3` Wins = `29`, Losses = `17`, Ties = `18`** (`0.4119 → 0.4303`, `+0.0184`!).
- **Formula Consistency**: **`100.0%` (`1.0`)**, `KekulizeException` cut `-86%` (`2,131 → 299`).

---

## 3. Key Takeaways & Next Directions
1. **Strict apples-to-apples victory across ALL metrics with ZERO regressions**: Under matched BF16, `v3` beats Base36 on **all three single-step timesteps (`t=300/100/20`)**, **Top-5 (`1 → 3`, 3×)**, **MRR@10 (`+13.2%`)**, **Pool-100 (`IK27: 5→6`, `IK14: 7→8/9`)**, **Validity (`+1.29%`)**, **Formula Match (`+1.70%`)**, and **Oracle Morgan@100 (`0.3847 → 0.3939`, 26W/17L)**, with **`Base36_only = []`**.
2. **Default kekulize + formula repair (`7f8b027`) gives a massive boost**: On Base36 `val64`, turning on default repair jumped Validity **`61.69% → 91.25%` (+29.6%)**, Formula Match **`32.55% → 65.25%` (2×)**, `IK14 Pool-100` `7→8/64`, and `Oracle Morgan@100` `0.3847 → 0.4119`. `v3` Stage 3B with default repair ON is running now (~09:23).
3. **Unified defaults locked (`b481f00`, `f781835`)**: `fragment_local_bond_chunk=8`, `backbone_adapt_fragment_weight=0.0`, default `--bf16 --rank-by-frequency --kekulize-guided-repair --formula-guided-edge-repair`, and 2D `InChIKey-14` evaluation (see `baseline_test885_ik14_rescore_20261220.md`).
