# Experiment Record: `Ours_v3_Stage3B` Full `test885` Benchmark (`InChIKey-14`)

- **Date**: 2026-12-20 (`10:03:48` ~ `15:57:44` CST, 4-shard parallel on 1× A800-80GB, effective `23.56 s/spec`)
- **Dataset**: `NIST20_third_subset` official test split (`N = 885` spectra)
- **Checkpoint**: `checkpoints/decoders/fragments/v3_corr_6ep/best.pt` (**NO Reranker**, full 500 diffusion steps, BF16, `--rank-by-frequency`, default posterior projection ON, seed=43)
- **Unified Evaluation Standard**: 2D Connectivity **`InChIKey-14`** (`baseline/src/reproduction/evaluate_predictions.py --skip-mces`)
- **Commits**: Inference `ad162bc`, Merge fix `ceb083f`

---

## 1. Full `test885` Results (`N = 885`, Unified `InChIKey-14`)

| Model | Top-1 (IK14) | Top-5 (IK14) | Top-10 (IK14) | **Pool-100 (IK14)** | **Pool-100 (IK27)** | MRR@10 | Top-1 / Top-10 Tanimoto | Top-1 Morgan | **Oracle-Morgan@100** | FGSim | Formula Consist. | Coverage |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **DiffMS** | 10 (`1.13%`) | 28 (`3.16%`) | 37 (`4.18%`) | 79 (`8.93%`) | 64 (`7.23%`) | `0.01977` | `0.1078 / 0.2065` | `0.0730` | `0.2106` | `0.1446` | `12.54%` | `26.10%` |
| **Base36** *(raw decoding)* | **20 (`2.26%`)** | **55 (`6.21%`)** | **73 (`8.25%`)** | 94 (`10.62%`) | 85 (`9.60%`) | **`0.03897`** | `0.3194 / 0.4542` | `0.2027` | `0.3559` | `0.4361` | `97.74%` | `97.85%` |
| **Ours_v3_Stage3B** *(NO Reranker)* | 19 (`2.15%`) | 50 (`5.65%`) | 69 (`7.80%`) | **101 (`11.41%`)** | **93 (`10.51%`)** | `0.03685` | **`0.3201 / 0.4598`** | **`0.2035`** | **`0.3839`** | **`0.4451`** | **`98.53%`** | **`98.64%`** |
| **FRIGID** *(230M PubChem + MIST-4M + ICEBERG)* | 100 (`11.30%`) | 126 (`14.24%`) | 139 (`15.71%`) | 144 (`16.27%`) | 124 (`14.01%`) | `0.12589` | `0.2677 / 0.3063` | `0.2372` | `0.2819` | `0.3319` | `21.47%` | `43.62%` |

### Per-Draw Decoding Breakdown (`Ours_v3_Stage3B`, `88,500` draws total)
- **Pre-repair (Raw Diffusion)**: `Validity = 60.65%`, `FormulaMatch = 25.26%`
- **Post-repair (Default Posterior Projection)**: `Validity = 92.84%`, `FormulaMatch = 65.09%`, `UniqueValid = 50.95%` (vs `Base36` `23.97%`)

> **Fairness note**: Historical `Base36` `test_top100.jsonl` was generated without `--kekulize-guided-repair` / `--formula-guided-edge-repair`. For publication, symmetric ablation (both repair OFF and both repair ON, as already verified on `val64`) must be reported.

---

## 2. Head-to-Head & Error Profile (`N = 885`)

- **`Ours_v3_Stage3B` vs `Base36` (`IK14 Pool-100`)**:
  - `Both = 77`, **`v3_only = +24`**, `Base36_only = -17` (**net `+7`**, breaking 100 hits: `101 / 885`).
  - `Oracle-Morgan@100` (`|Δ| > 0.01`): **`v3` Wins = `454`**, Losses = `203`, Ties = `228` (**`2.24 : 1` win ratio**, `+0.0280` mean gain).
- **`Ours_v3_Stage3B` vs `FRIGID` (`IK14 Pool-100`)**:
  - `Both = 24`, **`v3_only = +77`**, `FRIGID_only = -120` — highly complementary! `Ours_v3` uniquely solves **77** test spectra that 230M-pretrained FRIGID fails on, and beats FRIGID on `Oracle-Morgan@100` (`0.3839` vs `0.2819`), `Top-1/10 Tanimoto`, `FGSim`, `Formula Consistency`, and `Coverage` (`98.64%` vs `43.62%`).
- **Error Profile on `FRIGID_only` (`N = 120`)**:
  - Mean heavy atoms: **`17.6`** (smaller than overall `test885` mean `20.7`).
  - `v3` `Oracle-Morgan@100` on `FRIGID_only`: mean = `0.3168`, `>= 0.70`: only `2 / 120`, `>= 0.50`: only `15 / 120`.
  - **Key takeaway**: The `FRIGID_only` gap is NOT a 1-bond local repair issue — it is a **global scaffold coverage / training data scale (28.8k vs 230M+4M)** gap. Meanwhile, within `v3`'s own `101` Pool-100 hits, pure frequency ranking buries **`32` true hits** in Ranks `11–100`.
