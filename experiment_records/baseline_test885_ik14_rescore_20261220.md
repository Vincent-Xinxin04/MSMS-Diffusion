# Unified `test885` Baseline Benchmark — 2D `InChIKey-14` vs Legacy `InChIKey-27`

- **Date**: 2026-12-20
- **Evaluator Commits**: `b481f00` (`src/metrics/molecular_metrics.py`) + `f781835` (`baseline/src/reproduction/evaluate_predictions.py`)
- **Dataset Split**: `NIST20_third_subset/test` (`885` spectra)
- **Chiral / Stereochemical Ground-Truth Spectra**: **`237 / 885` (`26.8%`)** (non-`-UHFFFAOYSA-` InChIKey block 2)
- **Source Predictions (unchanged, zero GPU re-inference)**:
  - `checkpoints/baselines/Base36/NIST20-third/predictions/test_top100.jsonl`
  - `checkpoints/baselines/DiffMS/NIST20-third/predictions/test_top100.jsonl`
  - `checkpoints/baselines/FRIGID/NIST20-third/predictions/test_top100.jsonl`
  - Ground truth: `checkpoints/archive/baseline_comparison/data/test_ground_truth.jsonl`

## Summary Table (`n = 885`)

| Model | Protocol | Top-1 | Top-5 | Top-10 | Pool-100 | MRR@10 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Base36** | Legacy `IK27` | `17` (`1.92%`) | `49` (`5.54%`) | `66` (`7.46%`) | `85 / 885` (`9.60%`) | `0.03393` |
| **Base36** | **Standard `IK14`** | **`20` (`2.26%`)** | **`55` (`6.21%`)** | **`73` (`8.25%`)** | **`94 / 885` (`10.62%`)** (`+9`) | **`0.03897`** |
| **DiffMS** | Legacy `IK27` | `7` (`0.79%`) | `21` (`2.37%`) | `28` (`3.16%`) | `64 / 885` (`7.23%`) | `0.01446` |
| **DiffMS** | **Standard `IK14`** | **`10` (`1.13%`)** | **`28` (`3.16%`)** | **`37` (`4.18%`)** | **`79 / 885` (`8.93%`)** (`+15`) | **`0.01977`** |
| **FRIGID** | Legacy `IK27` | `85` (`9.60%`) | `107` (`12.09%`) | `119` (`13.45%`) | `124 / 885` (`14.01%`) | `0.10711` |
| **FRIGID** | **Standard `IK14`** | **`100` (`11.30%`)** | **`126` (`14.24%`)** | **`139` (`15.71%`)** | **`144 / 885` (`16.27%`)** (`+20`) | **`0.12589`** |
| **MSAnchor** | Legacy `IK27` | `3` (`0.34%`) | `27` (`3.05%`) | `33` (`3.73%`) | `48 / 885` (`5.42%`) | `0.01391` |
| **MSAnchor** | **Standard `IK14`** | **`3` (`0.34%`)** | **`27` (`3.05%`)** | **`34` (`3.84%`)** (`+1`) | **`50 / 885` (`5.65%`)** (`+2`) | **`0.01407`** |

## Rationale
- Standard CID/HCD MS/MS spectra do not resolve 3D enantiomers, and 2D molecular graph diffusion models do not predict chiral tags (`@`/`@@`).
- Matching the 14-character 2D connectivity layer (`InChIKey-14`, first block before `-`) without filtering chiral test spectra aligns with MassSpecGym, DiffMS, and FRIGID evaluation standards and fairly recovers +9 to +20 valid 2D hits across all 2D baselines.
