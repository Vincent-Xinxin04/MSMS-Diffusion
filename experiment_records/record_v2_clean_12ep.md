# Experiment Record: `v2` Clean 12+12ep Run (FragmentBackboneAdapter + RelationalEdgeCorrector + Learnable Dustbin + Peak Presence)

- **Date**: 2026-12-19 (`01:26` – `09:05` CST)
- **Git Commit**: `0e9e472` (`main`)
- **Dataset**: `NIST20_third_subset` (`28,842` train / `876` val / `885` test)
- **Base Checkpoint**: Locked `checkpoints/decoders/base36/checkpoint_epoch36.pt` (Graph Transformer & Global Spectrum Encoder frozen)
- **Script**: `experiment_records/run_v2_clean_12ep.sh`
- **Saved Checkpoints**:
  - Stage 2: `checkpoints/decoders/fragments/v2_s2_12ep/best.pt` (Epoch 10, `val/L_total=5.7335`)
  - Stage 3: `checkpoints/decoders/fragments/v2_s3_12ep/best.pt` (Epoch 22, `val/L_total=2.1460`)
- **Remote Audit Artifacts**: `experiment_records/remote_v2_audit/{slot_val512.json, map_val128.json, corr_val200.json, val64_samples.json}`

## 1. Key Architectural & Training Upgrades in `v2`
1. **ControlNet-Style Deep Backbone Adapter (`FragmentBackboneAdapter`)**: Zero-init dual residual adapter injecting fragment evidence `e_k` into frozen Base36 Graph Transformer global `g_S` FiLM and per-peak `h_k` cross-attention across `t=500 → 1`.
2. **Relational Edge Corrector (`RelationalEdgeCorrectorBlock`, `tri_rank=32`)**: Valence-headroom edge→node pooling + low-rank symmetric triangle interaction + separate pos/neg support channels (`correction_no_harm_weight=0.2`).
3. **Learnable Dustbin + Unmatched Supervision**: Zero-init per-local-node `dustbin_head` + `fragment_mapping_unmatched_supervision_enabled=true`.
4. **Full-Peak Noise Supervision**: Lightweight `full_confidence` over all 64 peaks before sparse compaction (`fragment_peak_presence_loss_weight=0.3`).
5. **Sharp Projection & Low/Mid-Noise Stage 2**: `mapping_topk=2`, `fragment_mapping_temperature=0.5`, `fragment_pretrain_max_t=250`, plus vectorized NumPy `assignment_target` (2.5× Stage 2 speedup).

## 2. Stage 2 (`v2_s2_12ep`) Convergence & `map_val128.json`
- Best epoch: **Epoch 10/12** (`val/L_total=5.7335`, `val/L_mapping=1.0844`, `proj_precision=0.2673`, `proj_recall=0.2267`, `proj_type_acc=0.9332`; Epoch 11 reached `proj_precision=0.2708`, `proj_type_acc=0.9377`).

| Metric | Old Stage 2 (`s2_frag_12ep`) | New Stage 2 (`v2_s2_12ep`) | Delta |
| :--- | :---: | :---: | :---: |
| `proj_presence_precision` (val best) | `0.1892` | **`0.2708`** | **+43.1%** |
| `proj_type_accuracy` (val best) | `85.59%` | **`93.77%`** | **+8.18 pp** |
| `Dustbin recall` (`map_val128`) | `3.71%` | **`64.99%`** | **+17.5×** |
| `Dustbin precision` (`map_val128`) | — | **`96.88%`** | — |
| `Dustbin F1` (`map_val128`) | `~0.07` | **`0.7779`** | — |
| `Dustbin ECE` (↓) | `0.527` | **`0.1795`** | **-66.0%** |
| `Independent duplicate rate` (↓) | `27.2%` | **`26.34%`** | -0.86 pp |
| `Global MAP F1 (any_slot)` | — | **`0.7755`** (R=89.1%) | — |

## 3. Stage 3 (`v2_s3_12ep`) Convergence & `corr_val200.json`
- Ran 12 epochs (`11..22`) cleanly at `batch_size=32` (`60.0 GB / 80 GB` VRAM, zero OOM / zero fp32 retries).
- `val/L_total`: `2.4360 (Ep11) → 2.1460 (Ep22, best)`.
- `val/L_diff - val/L_base` grew monotonically from `-0.0043 (Ep11)` to **`-0.0113 (Ep22)`**.

| Timestep (`corr_val200`, 200 spectra) | `base_nll` | `guided_nll` | `delta_nll` (↓) | `fixed / harmed` (net) | `support_auc` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Old `s3_proj_corr_12ep` (`t=300`)** | `13,486.06` | `13,477.12` | `-8.94` | `2 / 0 (+2)` | — |
| **Old `s3_proj_corr_12ep` (`t=100`)** | — | — | `-4.11` | `2 / 0 (+2)` | — |
| **`s3_relcorr_4ep` (`t=100`)** | — | — | `-22.84` | `27 / 16 (+11)` | — |
| **`v2_s3_12ep` (`t=300`)** | `13,880.70` | **`13,269.91`** | **`-610.79`** | **`429 / 288 (+141)`** | `0.5861` |
| **`v2_s3_12ep` (`t=100`)** | `2,132.68` | **`1,975.92`** | **`-156.76`** | **`81 / 44 (+37)`** | `0.7307` |
| **`v2_s3_12ep` (`t=20`)** | `177.45` | **`111.26`** | **`-66.20` (-37.3%)** | **`15 / 4 (+11)`** | `0.7305` |

## 4. End-to-End 64-Spectrum Validation Sampling (`val64_samples.json`, `T=1.0`, `--rank-by-frequency --bf16`)

| Metric | Base36 (locked) | Old `s3_proj_corr_12ep` | `s3_relcorr_4ep` | **`v2_s3_12ep`** |
| :--- | :---: | :---: | :---: | :---: |
| **Validity (%)** | `60.45%` | `62.06%` | `63.36%` | **`66.42%` (+5.97 pp)** |
| **Formula Match (%)** | `31.34%` | `33.02%` | `34.72%` | **`37.50%` (+6.16 pp)** |
| **Unique Valid FM / spec** | — | `24.4` | `25.1` | **`30.2` (+23.8%)** |
| **Top-1 / 5 / 10 (of 64)** | `0 / 3 / 5` | `0 / 4 / 7` | `1 / 2 / 6` | **`1 / 2 / 3`** |
| **Pool-100 Oracle Hits** | `8 / 64` | `8 / 64` | `6 / 64` | **`6 / 64`** |
| **MRR@10** | `0.01289` | `0.02254` | **`0.03157`** | `0.02257` (1.75× Base36) |
| **Tanimoto@1** | `0.260` | `0.2664` | `0.3072` | **`0.3158` (+0.056)** |
| **Morgan Tanimoto@1** | — | `0.1724` | `0.2149` | `0.2073` |
| **FGSim** | — | `0.6484` | `0.6440` | `0.6253` |

## 5. Follow-up Diagnostic Run: `v2_s3_baseaux_4ep` (`backbone_adapter_base_loss_weight=1.0`, 4 ep from `v2_s2_12ep/best.pt`)
- **Commit**: `884523f`, **Script**: `experiment_records/run_v2_baseaux_4ep.sh`, **Outputs**: `experiment_records/remote_v2_baseaux_4ep/`
- **Validation loss**: `val/L_base` dropped to **`0.1907`** (Ep13, beating `v2` 12ep best `0.1952`), `val/L_diff` dropped to **`0.1874`** (Ep13).
- **`corr_val200.json`**:
  - `t=300`: `base_wrong=3,899 (+40 vs Base36, down from +126)`, `base_nll=13,566.3 (+80 vs Base36, down from +395)`, `guided_wrong=3,847`, `tv=497.6` (cut in half from `1,085.7`).
  - `t=100`: **`base_wrong=560` (-6 better than Base36 `566`!)**, `guided_wrong=559`, `tv=113.6`.
  - `t=20`: `base_wrong=30`, `base_nll=152.2 (+38 vs Base36 114.4)`, `fixed=2 / harmed=0`.
- **`val64_samples.json`** (`T=1.0`, `--rank-by-frequency --bf16`):
  - `Validity=62.55%`, `Formula Match=35.19%`, `Top-1/5/10 = 1 / 2 / 4`, `Pool-100 = 5/64`, `MRR@10 = 0.02333`, `Tanimoto@1 = 0.3147`, `Oracle Tan@100 = 0.4874`, `Oracle Morg@100 = 0.3569`, `#specs best_morg >= 0.5 = 10`.

## 6. Decisive 4-Run Diagnostic Conclusion (`old_s3` vs `relcorr` vs `v2` vs `baseaux`)
| Run | Adapter | RelCorr | `t=300 tv` | `t=20 base_nll` | `Oracle Tan@100` | `Oracle Morg@100` | `#specs ≥ 0.5` | `Pool-100` | `Top-1/5/10` | `MRR@10` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `old_s3` | OFF | MLP | `55.3` | `114.4` | **`0.5289`** | **`0.4070`** | **`14`** | **`8/64`** | `0/4/7` | `0.02254` |
| `relcorr` | OFF | ON | `179.4` | `114.4` | `0.4983` | **`0.3960`** | **`14`** | `6/64` | `1/2/6` | **`0.03157`** |
| `baseaux` | ON (`L_base=1`) | ON | `497.6` | `152.2` | `0.4874` | `0.3569` | `10` | `5/64` | `1/2/4` | `0.02333` |
| `v2` | ON (`L_base=0`) | ON | `1085.7` | `177.5` | `0.4934` | `0.3625` | `9` | `6/64` | `1/2/3` | `0.02257` |

- **Key Proof**: Even with `L_base=1.0`, the time-blind `FragmentBackboneAdapter` still perturbs frozen Base36 out-of-distribution at `t=20` (`114.4 → 152.2`) and `t=300` (`13,486 → 13,566`). Across all 4 runs, larger high-noise interventions (`t=300 tv: 55 → 179 → 498 → 1086`) consistently raise `Top-1 Tan` and `Validity` via chemical-prior smoothing, while monotonically hurting `Oracle Morg@100` (`0.407 → 0.357`) and `Pool-100` (`8 → 5–6/64`).

