# Fragment pipeline stages 2–3: 2026-12-14 result

## Decision

The staged fragment model **did not beat either the locked Base36 result or FRIGID**. Keep the immutable Base36 checkpoint as the default and reference. Preserve this run as a diagnostic experiment; do not advance to stage 4 or train a reranker from these candidates. The current candidate pool is too small in exact-target coverage to beat FRIGID at Top-5/Top-10 by reranking alone.

## Run identity and artifacts

- Run directory on the server: `checkpoints/decoders/fragment_pipeline_20261214_stage2_stage3_diag/`
- Code commit recorded by the launcher: `7744ba350668224be38ae259f6f2833762f4782e`
- Config snapshot: `experiment_records/config_snapshots/base36_fragment_staged_20261213.yaml`
- Seed: 42; two GPUs; NIST20 third-subset data only.
- The original Base36 weights were read as the parent and were not overwritten.
- Base36 parent path: `checkpoints/decoders/base36/checkpoint_epoch36.pt`; its SHA-256 is preserved in `01_base36/base36_checkpoint_sha256.txt`.
- Stage 2 best/latest/last-epoch checkpoint SHA-256: `bcd72e6c37ee454feac13b16a580f193ba002de6b83d8af731937bd491eee1a6`.
- Stage 3 best/latest/last-epoch checkpoint SHA-256: `ed9dbf64a5a4a21516e56b3fad776c5e45f6bcf8f16a243ca1f7acbdd57191d0`.
- The full per-stage commands, resolved configs, input hashes, per-epoch metrics, fixed phase diagnostics, and checkpoints remain under the run directory. Evaluation and audit outputs are also retained there.

## Training actually run

| Stage | Training and initialization | Objective and learned modules | Completion |
|---|---|---|---|
| 2 — `fragment_pretrain` | Initialize from Base36 epoch 36. Freeze the spectrum encoder and Base diffusion. Train the fragment branch for 12 epochs on annotated third-subset training data; batch 32/GPU, global batch 64. Use 32 local atoms, 64 local edges, mapping top-k 4, `partial_sinkhorn`, and sparse local-head computation. | Fragment/local-graph, local-bond, fragment-to-parent mapping, confidence, and related annotation losses. No diffusion or projection-corrector loss in this stage. | 2026-12-14 02:23:10–04:41:30 +08:00 |
| 3 — `projection_corrector` | Warm-start from stage 2; keep Base36 and the spectrum encoder frozen. Train for 12 additional epochs (the saved config uses total epoch numbering through 24), batch 32/GPU, global batch 64. The local fragment representation stays fixed; train the parent mapping query/key projections, peak-time gate, and edge corrector. | `L_diff + L_projection`. `fragment_peak_time_gate_enabled=true`, continuous support gate enabled, `correction_trust_gate_enabled=false`, `correction_error_focus_weight=0`. Fresh optimizer at the phase boundary. | 2026-12-14 04:41:31–06:32:47 +08:00 |

Stage 4 joint fine-tuning was not run.

## Learning and overfit diagnostics

The permitted no-gradient validation diagnostics were not used for checkpoint selection or parameter tuning.

- Stage 2 fragment objective fell from **12.661** at phase start to **3.463** at phase end. Its fixed validation diagnostic reported total fragment loss **3.474** and mapping loss **1.832** over 831 evaluable annotated records. Train and validation losses are close; this does not show obvious overfitting, but it also does not establish that the learned evidence improves generation.
- Stage 3 total objective fell from **1.292** to **1.078**; validation diagnostic was **1.114** over 831 records. Again, there is no large train/validation gap. However, validation projection-presence precision was only **0.152**, recall **0.326**, pair coverage **0.838**, annotation coverage **0.611**, and bond-type accuracy **0.799**. The projection is broad and not sufficiently precise.

### Teacher-forced correction audit

After test evaluation, the predeclared full-validation audit ran on all 876 annotated validation spectra at `t=300/100/20`, with annotations used only after the model forward pass. Results are aggregated in `04_teacher_forced_audit/full_validation_summary.json`; the two source shards and command manifest are retained alongside it.

| Timestep | Fixed / harmed edges | Base → guided wrong edges | Base → guided NLL per pair | Support AUC | Paired 95% CI of per-spectrum net fix rate |
|---:|---:|---:|---:|---:|---:|
| 300 | 32 / 35 | 16,731 → 16,734 | 0.260531 → 0.260417 | 0.594 | [-0.000267, 0.000131] |
| 100 | 21 / 5 | 2,363 → 2,347 | 0.037632 → 0.037497 | 0.673 | [0.000071, 0.000408] |
| 20 | 1 / 2 | 127 → 128 | 0.002641 → 0.002546 | 0.681 | [-0.000047, 0.000007] |

The clearest positive signal is at `t=100`, but the absolute gain is small. At `t=300` and `t=20`, fixes do not exceed harms. Support recall is high (about 0.91–0.94), while support precision is only about 0.09–0.10, so the support signal includes many non-bond pairs. This supports investigating evidence reliability and mapping ambiguity; it does not justify simply increasing correction strength. The already rejected `correction_error_focus_weight=0.2` experiment and prior negative time-gate screens should not be repeated unchanged.

## Locked 885-spectrum test result

Protocol: seed 42; 100 candidates per spectrum (88,500 total); up to 32 final-step attempts; connected-candidate filter on; formula-guided repair off; bond-presence logit bias 0; cached single-condition encoding. MCES was skipped by request. All 885 references are in the denominator.

| Method | Top-1 | Top-5 | Top-10 |
|---|---:|---:|---:|
| Stage 3 fragment pipeline | **13/885 (1.47%)** | **36/885 (4.07%)** | **61/885 (6.89%)** |
| Locked Base36 historical result | 17/885 (1.92%) | 49/885 (5.54%) | 66/885 (7.46%) |
| FRIGID fine-tuned | 85/885 (9.60%) | 107/885 (12.09%) | 119/885 (13.45%) |

Against Base36, stage 3 changed the aggregate hits by **−4/−13/−5**. FRIGID has 499 unsupported spectra; they remain failures in the full 885-spectrum denominator. This is an aggregate comparison only: the historical Base36 candidate outputs were not regenerated, so a per-spectrum paired Base36 comparison is unavailable. The test set has also been used in prior development and is an internal comparison, not an untouched final generalization estimate.

Other unified metrics for stage 3: validity **0.6436**, uniqueness **0.8915**, all-candidate formula match **0.3428**, Top-10 formula consistency **0.9273**, Tanimoto@1/5/10 **0.3155/0.4135/0.4538**, Morgan Tanimoto@1/5/10 **0.1994/0.2791/0.3178**, FGSim **0.6509**, MRR@10 **0.0265**. MCES@1/5/10 are null because that calculation was explicitly skipped.

The exact target appeared somewhere in the stage-3 100-candidate pool for only **90/885** spectra (10.17%). The previous Base36 pool-oracle record is 85/885. This is a small pool-recall gain, but the stage-3 ranking is worse. Since FRIGID reaches 107 Top-5 and 119 Top-10 hits, even a perfect reranker on the present 90-hit pool cannot exceed FRIGID at Top-5 or Top-10. Keep the candidate budget fixed at 100 as planned; improve what the generator places in those 100 candidates before considering reranking.

## Next decision

1. Keep the Base36 checkpoint as the default; retain stage 2/3 weights and reports as experimental artifacts.
2. Do not start stage 4 or a reranker from this result.
3. Any next fragment experiment should be a single method change aimed at reducing false parent-atom/edge support and improving exact-target recall within the same 100-candidate budget. The teacher-forced audit is evidence for that diagnosis, not a reason to tune against validation or repeat the rejected stronger-correction/time-gate variants.
