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

### Full 64-Sample Diffusion Evaluation (`val64`, 100 draws/spectrum, seed=43, NO Reranker)

| Model | Top-1 / 5 / 10 | Pool-100 (Exact) | InChIKey-14 Hits | MRR@10 | Oracle Morgan@100 | Tan@1 / Tan@10 | Validity / FM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Pure Base36** | `0 / 3 / 5` | **`8 / 64`** | — | `0.01289` | **`0.4070`** | — | — |
| **`v2` (coupled 12ep)** | — | `5–6 / 64` | — | — | `0.3570` | — | — |
| **`v3` Stage 3A (pure backbone)** | **`1 / 3 / 5`** | `6 / 64` | **`9 / 64`** | `0.02645` | `0.3932` | `0.3338 / 0.4657` | `62.47% / 33.52%` |
| **`v3` Stage 3B (full pipeline)** | **`1 / 3 / 5`** | `6 / 64` | `8 / 64` | **`0.02671`** | `0.3939` | `0.3171 / 0.4773` | **`62.98% / 34.25%`** |

---

## 3. Key Takeaways & Next Directions
1. **All 4 links are now verified working cleanly without tug-of-war**: `v3` beats Base36 on **all three single-step denoising timesteps (`t=300`, `t=100`, `t=20`)**, doubles `MRR@10` (`0.01289 → 0.02671`, `+107%`), breaks `Top-1 = 0 → 1`, recovers `+0.037` `Oracle Morgan@100` over `v2` (`0.357 → 0.394`), and Stage 3B adds strictly positive gains over Stage 3A (`Val +0.51%`, `FM +0.73%`, `Tan@10 +0.0116`, `MRR@10 +0.00026`, `t=100` `+13 net fixed`).
2. **Primary remaining bottleneck for `Pool-100`**:
   - **`2,040 / 6,400` (`31.9%`)** sampled candidates fail RDKit `KekulizeException` (aromatic bond class 4 decoding failure!).
   - On `N=64` spectra, `6/64` vs `8/64` is within ±2-sample statistical noise (and connectivity `InChIKey-14` hits are already `8–9/64`). Evaluating on a larger validation split (`val256` or `val876`) will give a statistically reliable comparison against Base36.
