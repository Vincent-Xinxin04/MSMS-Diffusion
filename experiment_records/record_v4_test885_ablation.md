# `v4` 4-Module Ablation on Full `NIST20_third_subset` `test885` (Unified 2D `InChIKey-14`)

- **Date**: 2026-12-22
- **Code Commits**: `24b6883` (Module 2 & 3 training) + `0ebea99` (Module 4 3-pillar engineering reranker)
- **Dataset**: `NIST20_third_subset` official test split (`N = 885` spectra), 100 candidates / spectrum, `seed = 43`, `final_step_attempts = 32`, `require_connected = True`, `bf16 = True`, zero external MIST / PubChem.
- **Locked Base**: `Base36_v1` (`checkpoints/decoders/base36/checkpoint_epoch36.pt`)

## 1. Main 4-Module Ablation Table (`test885`, Unified 2D `InChIKey-14`)

| Row / Model | Top-1 | Top-5 | Top-10 | **Pool-100 (IK14)** | Pool-100 (IK27) | MRR@10 | Top-10 Tanimoto | Top-10 Morgan | FGSim | `initV` / `initFM` *(pre-repair)* | Coverage |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `DiffMS` *(baseline, no MIST)* | `10 (1.13%)` | `28 (3.16%)` | `37 (4.18%)` | `79 (8.93%)` | `64` | `0.0198` | `0.2065` | — | `0.1446` | — | `26.10%` |
| **Row 1**: `Base36_v1_raw` *(0-repair)* | `20 (2.26%)` | `55 (6.21%)` | `73 (8.25%)` | `94 (10.62%)` | `85` | `0.0390` | `0.4542` | `0.3205` | `0.4361` | — | `97.85%` |
| **Row 1**: `Base36_v1_repair` *(symmetric repair ON)* | `20 (2.26%)` | `50 (5.65%)` | `68 (7.68%)` | `97 (10.96%)` | `89` | `0.0373` | `0.4564` | `0.3169` | `0.4432` | `57.19% / 23.35%` | `98.42%` |
| `Ours_v3_Stage3B` *(previous, no reranker)* | `19 (2.15%)` | `50 (5.65%)` | `69 (7.80%)` | `101 (11.41%)` | `93` | — | — | — | — | `60.65% / 25.26%` | `98.64%` |
| **Row 2**: `v4_Module2` *(8-d Topo + 6-d Peak Summary + LoRA)* | `21 (2.37%)` | `48 (5.42%)` | `69 (7.80%)` | **`105 (11.86%)`** | `91` | `0.0376` | `0.4625` | `0.3224` | `0.4424` | `57.75% / 24.35%` | `98.64%` |
| **Row 3**: `v4_Module3` *(+ Top-12 Proj + Unfrozen Map + Corrector)* | `20 (2.26%)` | `49 (5.54%)` | `70 (7.91%)` | **`111 (12.54%)`** | **`101`** | `0.0370` | `0.4642` | `0.3241` | `0.4511` | **`65.28% / 28.54%`** | **`98.64%`** |
| **Row 4**: `v4_Module4_Final` *(+ 3-Pillar Engineering Reranker)* | **`26 (2.94%)`** | **`60 (6.78%)`** | **`80 (9.04%)`** | **`111 (12.54%)`** | **`101`** | **`0.0443`** | **`0.4678`** | **`0.3352`** | **`0.4797`** | **`65.28% / 28.54%`** | **`98.64%`** |
| `FRIGID` *(230M PubChem + MIST-4M + ICEBERG)* | `100 (11.30%)` | `126 (14.24%)` | `139 (15.71%)` | `144 (16.27%)` | `124` | `0.1259` | `0.3063` | — | `0.3319` | — | `43.62%` |

- **Row 4 Reranker Weights** (selected strictly on `val64`, applied once to `test885`):
  - `log_freq = 0.25`, `mbr_morgan = 0.22`, `fit_stability = 0.10`, `neg_sa = 0.15`, `qed = 0.10`, `clean_pen = 0.08`, `phys_frag = 0.10`.
- **Overlap `v4_Module3` vs `Base36_v1_repair`**: `both = 84`, `v4_only = +27`, `base_only = -13` (`+14` net Pool-100 hits).
- **Overlap `v4_Module3` vs `FRIGID`**: `both = 23`, `v4_only = +88`, `FRIGID_only = -121`; `v4` `Oracle-Morgan@100 = 0.3905` vs `FRIGID = 0.2819`.

## 2. Heavy-Atom & Ring-Count Bucket Breakdown (`Pool-100`, `InChIKey-14`)

| Bucket (`N`) | `Base36_v1_repair` | `v4_Module2` | `v4_Module3` | `FRIGID` |
| :--- | :---: | :---: | :---: | :---: |
| **Heavy Atoms `<= 14`** (`265`) | `88 (33.2%)` | `94 (35.5%)` | **`97 (36.6%)`** | `59 (22.3%)` |
| **Heavy Atoms `15–18`** (`188`) | `6 (3.2%)` | `7 (3.7%)` | **`10 (5.3%)`** | `38 (20.2%)` |
| **Heavy Atoms `>= 19`** (`432`) | `3 (0.7%)` | `4 (0.9%)` | **`4 (0.9%)`** | `47 (10.9%)` |
| **Rings `0–1`** (`338`) | `87 (25.7%)` | `95 (28.1%)` | **`100 (29.6%)`** | `60 (17.8%)` |
| **Rings `= 2`** (`271`) | `9 (3.3%)` | `10 (3.7%)` | **`10 (3.7%)`** | `56 (20.7%)` |
| **Rings `>= 3`** (`276`) | `1 (0.4%)` | `0 (0.0%)` | **`1 (0.4%)`** | `28 (10.1%)` |

## 3. Forensic Error Findings Driving `v5`
1. **Aromatic Bond Deficit & `KekulizeException` Collapse on Big Molecules**:
   - `HA 15–18`: `AromB GT=7.96 vs Gen=4.32 (-3.63)`, `KekulizeException = 29.3%`
   - `HA 19–22`: `AromB GT=9.89 vs Gen=4.98 (-4.90)`, `DoubleB+SingleB = +5.08`, `KekulizeException = 37.9%`
   - `HA >= 27`: `AromB GT=10.02 vs Gen=4.23 (-5.79)`, `KekulizeException = 34.2%`
2. **Post-hoc `_reproject_invalid_aromatic_bonds` De-Aromatization Bug**:
   - Step 1 strips all 5 aromatic bonds of an almost-complete 5/6 aromatic ring before Step 2 can close the 1 missing aromatic bond.
3. **Adduct Coverage Discovery**:
   - `FRIGID` (`43.62%`) and `DiffMS` (`26.10%`) only cover `[M+H]+` (346) and `[M+Na]+` (37), outputting empty predictions on all `179` negative-mode spectra and `320` non-standard positive adducts, whereas our raw-peak model achieves `98.64%` coverage across all ion modes and adducts.
