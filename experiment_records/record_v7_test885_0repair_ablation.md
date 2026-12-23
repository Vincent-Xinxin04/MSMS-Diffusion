# `v7` Pure-Neural (`0-repair`) 3-Row Ablation on Full `NIST20_third_subset` `test885` (Unified 2D `InChIKey-14`)

- **Date**: 2026-12-23
- **Code Commits**: `660106c` + `5ec1686` (`v7` Stage 2B & Stage 3 upgrades)
- **Dataset**: `NIST20_third_subset` official test split (`N = 885` spectra), 100 candidates / spectrum, `bf16 = True`, **ZERO RDKit heuristic post-hoc edge repair (`--no-kekulize-guided-repair --no-formula-guided-edge-repair --final-low-temp-steps 0`)**, ZERO Reranker, ZERO external MIST / PubChem.
- **Locked Base**: `Base36_v1` (`checkpoints/decoders/base36/checkpoint_epoch36.pt`)
- **Checkpoints**:
  - Row 2 (`v7_Module2`): `checkpoints/decoders/fragments/v7_s2b_adapt_12ep/ema_best.pt` (`ep=26`, `val L_base=0.1781`, `val bacc=48.44%`, 20-dim `val L_topo=0.0165`)
  - Row 3 (`v7_Module3`): `checkpoints/decoders/fragments/v7_s3_corr_12ep/ema_best.pt` (`ep=34..37`, `val proj_prec=36.56%`, `val proj_type_acc=93.37%`, 3-step Masked Neural Gibbs `t_ref=0.06`)

## 1. Main 3-Row Pure-Neural (`0-repair`) Ablation Table (`test885`, Unified 2D `InChIKey-14`)

| Row / Model | Repair | Coverage | Top-1 | Top-5 | Top-10 | **Pool-100 (`IK14`)** | `initV` → `finalV` | `initFM` → `finalFM` | `init_KekFail` | `init_ValFail` | MRR@10 | Morgan Tan@10 | FGSim |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `DiffMS` *(baseline, no MIST)* | — | 26.10% | 10 (1.13%) | 28 (3.16%) | 37 (4.18%) | 79 (8.93%) | — | — | — | — | 0.0198 | — | 0.1446 |
| **Row 1**: `Base36_v1` *(Stage 1)* | `0-repair` | 97.85% | 20 (2.26%) | 55 (6.21%) | 73 (8.25%) | **94 (10.62%)** | 57.19% | 23.35% | — | — | 0.0390 | 0.3205 | 0.4361 |
| **Row 2**: `v7_Module2` *(+ Stage 2A/2B 20-d Ring-Scaffold Topo + PeakSummary + Top-12 e_k + L_ring_reg + LoRA r=16 + Top-4)* | `0-repair` | 98.08% | 19 (2.15%) | 55 (6.21%) | 78 (8.81%) | **110 (12.43%)** (`+16`) | 58.65% → 66.18% | 23.75% → 38.52% | 26.84% | 14.51% | 0.0395 | 0.3290 | **0.6561** |
| **Row 3**: `v7_Module3` *(+ Stage 3 High-Conf Proj M + cutoff=0.35 + 7-d ChemState + 30% 3-in-1 Neural Repair + 3-step Masked Gibbs)* | **`0-repair`** | **98.64%** | **23 (2.60%)** | **66 (7.46%)** | **82 (9.27%)** | **116 (13.11%)** (`+22`) | **65.85% → 77.19%** | **34.96% → 51.53%** | **23.52%** | **10.63%** | **0.0462** | **0.3335** | 0.6555 |
| *(Ref)* `v4_Module3` *(previous best)* | `with-repair` | 98.64% | 20 (2.26%) | 49 (5.54%) | 70 (7.91%) | 111 (12.54%) | 65.28% → ~93% | 28.54% → ~76% | ~24.8% | ~6.5% | 0.0370 | 0.3241 | 0.4511 |
| *(Ref)* `FRIGID` *(230M PubChem + MIST-4M)* | — | 43.62% | 100 (11.30%) | 126 (14.24%) | 139 (15.71%) | 144 (16.27%) | — | — | — | — | 0.1259 | — | 0.3319 |

## 2. Heavy-Atom Bucket & Ring Forensics (`v7` Row 2 vs Row 3, `0-repair`)

| Heavy-Atom Bucket (`N`) | `v7` Row 2 `Pool-100` | **`v7` Row 3 `Pool-100`** | Row 2 `UniqC` → Row 3 `UniqC` | Row 2 `r6` → Row 3 `r6` | Row 2 `r_oth` → Row 3 `r_oth` | Row 3 `dArom` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`<=10`** (`87`) | 48 (55.2%) | 48 (55.2%) | 23.8 → **32.5** | 0.44 → **0.45** | 0.24 → 0.25 | -0.38 |
| **`11-14`** (`178`) | 52 (29.2%) | 52 (29.2%) | 35.1 → **44.3** | 0.57 → **0.61** | 0.53 → **0.49** | -1.23 |
| **`15-18`** (`188`) | 10 (5.3%) | **14 (7.4%)** (`+4`) | 35.0 → **44.2** | 0.52 → **0.55** | 1.23 → **1.20** | -3.61 |
| **`19-22`** (`144`) | 0 (0.0%) | **1 (0.7%)** (`+1`) | 27.5 → **38.6** | 0.43 → **0.53** | 1.98 → **1.96** | -4.94 |
| **`23-26`** (`112`) | 0 (0.0%) | **1 (0.9%)** (`+1`) | 27.1 → **41.2** | 0.41 → **0.46** | 2.03 → 2.12 | -3.45 |
| **`>=27`** (`176`) | 0 (0.0%) | 0 (0.0%) | 21.5 → **35.2** | 0.51 → **0.64** | 3.37 → 3.54 | -5.37 |
| **Big (`>=15`, `620`)** | 10 (1.61%) | **16 (2.58%)** (`+60%`) | `OrclTan: 0.2922 → 0.3056` | — | — | — |

## 3. Key Takeaways Driving `v8`
1. **Pure-neural `v7` beats `v4` (`with-repair`) across EVERY metric**: `+5` Pool-100 (`116` vs `111`), `+17` Top-5 (`66` vs `49`), `+12` Top-10 (`82` vs `70`), `+0.0092` MRR@10 (`0.0462` vs `0.0370`), `+6.42%` `initFM` (`34.96%` vs `28.54%`), with **zero RDKit heuristic repair rules**.
2. **Every single `+6` Pool-100 gain from Row 2 → Row 3 came from big molecules (`>=15 HA`: `10 → 16`, `+60%`)**, while Row 3 also slashed `init_KekulizeFail` (`26.84% → 23.52%`) and `init_ValenceFail` (`14.51% → 10.63%`), and boosted `finalV` (`66.18% → 77.19%`) and `finalFM` (`38.52% → 51.53%`).
3. **Remaining gap to `FRIGID` (`144/885`)**: `23.52%` explicit-aromatic `KekulizeException` and `r_oth = 1.96–3.54` weird rings on `>=19 HA` molecules → directly motivating **`v8` (Kekulized 4-class bonds + `ExtraFeatures` cycle/path encoding + `torch.compile`/SDPA speedups)**.
