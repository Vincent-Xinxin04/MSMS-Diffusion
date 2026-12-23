# Experiment Record: `v8` 4-Class Kekulized + Pure-GPU `ExtraFeatures` Pure-Neural (`0-repair`) `test885` 3-Row Ablation

- **Date**: 2026-12-23 / 2026-12-24
- **Dataset**: `NIST20_third_subset` (`28,842` train / `876` val / `885` test; `265` small `<15 HA`, `620` big `>=15 HA`)
- **Evaluation Protocol**: Unified 2D `InChIKey-14`, `100` draws/spectrum, `500` reverse steps, **100% Pure-Neural (`0-repair`)**: `--no-kekulize-guided-repair --no-formula-guided-edge-repair --final-low-temp-steps 0`, frequency-first ranking (`--rank-by-frequency`), NO Reranker.
- **Checkpoints (on `hongyan_env`)**:
  - **Row 1 (`v8_base`)**: `checkpoints/v8_4class/stage1c_joint_55ep/ema_best.pt` (`55 ep`, `VA L_base = 0.1683`)
  - **Row 2 (`v8_s2b`)**: `checkpoints/v8_4class/stage2b_adapt_12ep/ema_best.pt` (`20 ep` Stage 2A + `12 ep` Stage 2B)
  - **Row 3 (`v8_s3`)**: `checkpoints/v8_4class/stage3_corr_12ep/ema_best.pt` (`12 ep` Stage 3, `VA pprec = 38.89%`, inference `gibbs=3 @ t=0.06`)

---

## 1. Full `test885` (`N = 885`) Unified 2D `InChIKey-14` Comparison

| Model (`test885`, `0-repair` unless noted) | `Top-1` | `Top-5` | `Top-10` | **`Pool-100`** | **`MRR@10`** | `finalV` | `finalFM` | `Kek%` | `Tan@1 / Tan@10` | Small (`<15 HA`, N=265) | Big (`>=15 HA`, N=620) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Base36_v1` (5-class Row 1, `0-repair`) | `20` (2.26%) | `55` (6.21%) | `73` (8.25%) | `94/885` (10.62%) | `0.0390` | — | — | — | — | — | — |
| `v4` (5-class, **with RDKit repair**) | — | — | — | `111/885` (12.54%) | — | — | — | — | — | — | — |
| `v7` Row 3 (5-class, `0-repair`) | `23` (2.60%) | `66` (7.46%) | `82` (9.27%) | `116/885` (13.11%) | `0.0462` | `77.19%` | `51.53%` | `23.52%` | — | `100/265` (37.74%) | `16/620` (2.58%) |
| **`FRIGID` (External SOTA Baseline)** | — | — | — | **`144/885` (16.27%)** | — | — | — | — | — | — | — |
| **`v8` Row 1 (`v8_base`, Stage 1)** | `31` (3.50%) | **`87` (9.83%)** | **`119` (13.45%)** | `159/885` (17.97%) | `0.0608` | `96.03%` | `64.36%` | `0.00%` | `0.2564 / 0.3946` | `112/265` (42.26%) | **`47/620` (7.58%)** |
| **`v8` Row 2 (`v8_s2b`, + Module 2)** | `28` (3.16%) | `87` (9.83%) | `115` (12.99%) | `156/885` (17.63%) | `0.0602` | `96.32%` | `64.98%` | `0.00%` | `0.2493 / 0.3963` | `116/265` (43.77%) | `40/620` (6.45%) |
| **`v8` Row 3 (`v8_s3`, + Module 3)** | **`36` (4.07%)** | `81` (9.15%) | `118` (13.33%) | **`162/885` (18.31%)** | **`0.0647`** | **`96.91%`** | **`67.56%`** | **`0.00%`** | `0.2549 / 0.3958` | **`117/265` (44.15%)** | `45/620` (7.26%) |

---

## 2. Key Findings & Diagnosis for `v8.1`

1. **Major Milestone Achieved**:
   - `v8` Row 3 reaches **`162/885 (18.31%)`** in 100% pure-neural `0-repair` (NO Reranker), beating **`FRIGID` (`144/885 = 16.27%`) by `+2.04%` (`+18` molecules)** and beating `v7` Row 3 (`116/885 = 13.11%`) by **`+5.20%` (`+46` molecules)**, with `Kek% = 0.00%`, `finalV = 96.91%`, `finalFM = 67.56%`, `MRR@10 = 0.0647` (`+40%` vs `v7`), and `2.81×` big-molecule hit rate (`16 → 45`).
2. **Exact Root Cause of Non-Monotonic Row 1 → Row 2 Dip (`159 → 156`)**:
   - **Stage 3 (Module 3) delivered strong net gains over Row 2**: `Top-1: 28 → 36 (+8)`, `Pool-100: 156 → 162 (+6)`, `MRR@10: 0.0602 → 0.0647 (+7.5%)`, `finalFM: 64.98% → 67.56% (+2.58%)`, `Big: 40 → 45 (+5)`.
   - **Stage 2B (Module 2 Adapt) suffered two specific bugs**:
     1. `FragmentBackboneAdapter.build_peak_summary` checked `local_edge_prob.shape[-1] >= 5`, silently zeroing out all 3 bond-density features (`single_d`, `multi_d`, `arom_d`) under 4-class bonds.
     2. Unfreezing the top 4 backbone layers at `base_diffusion_lr = 2.5e-5` drifted the 55-epoch converged `v8_base` weights (`VA L_base` degraded from `0.1683` to `0.1779`), costing `-7` big-molecule hits (`47 → 40`) while gaining `+4` small-molecule hits (`112 → 116`).
3. **Actionable `v8.1` Fix (Reuse `v8_base` & `v8_s2a` — ~1.5h total retrain)**:
   - Fix `build_peak_summary` to support 4-class bonds (`>= 4`: single / double / triple bond densities).
   - Keep `v8_base` backbone frozen (or `base_diffusion_lr = 0`, `backbone_adapt_unfreeze_top_layers: 0`) in Stage 2B, training only zero-initialized `FragmentBackboneAdapter` + `GlobalTopologyHead (20-d)` + LoRA (`r=16`) so `VA L_base` strictly improves below `0.1683` and preserves all `47` big-molecule hits.
   - Retrain Stage 3 on top of clean `v8.1` Stage 2B (with gentler 4-class `corrector_neural_repair_prob: 0.10–0.15` and 15 epochs so `VA pprec` converges past `42%`) to achieve a strictly monotonic `Row 1 (17.97%) < Row 2 (~19.2%) < Row 3 (~20.3%+)` ablation table.
