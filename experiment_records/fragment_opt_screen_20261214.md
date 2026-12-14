# Fragment optimization screen — 2026-12-14

## Decision

No change from this screen is ready for the default configuration or a full training run. Keep the locked Base36 checkpoint and the original Stage 2/3 checkpoints. The local atom-type loss, Top-1/2/3 mapping cutoffs, and projection ranking loss did not show a reliable end-to-end benefit. The screen pilot weights can be removed after this record is saved; its diagnostics and paired generated structures are retained on the server.

## Scope and provenance

- Run: `checkpoints/decoders/fragment_opt_20261214_screen01/`
- Code: main commit `99d2350`; the screen launcher and edge-level correction audit were pushed to GitHub and pulled on the server before use.
- Data: NIST20 third-subset train/validation only. Validation was used only for post-forward diagnostics.
- Base checkpoint: `checkpoints/decoders/base36/checkpoint_epoch36.pt`, SHA-256 `25150b8a3dd90bcd6a9c2e81e3690268403dec42249d0966181a0d5f7f5e41f9`.
- Stage 2 parent: `checkpoints/decoders/fragment_pipeline_20261214_stage2_stage3_diag/02_fragment_branch/latest.pt`, SHA-256 `bcd72e6c37ee454feac13b16a580f193ba002de6b83d8af731937bd491eee1a6`.
- No Base36 or original Stage 2/3 checkpoint was modified. No full-length training was started.

## Experiments and results

| Screen | Setup | Result | Decision |
|---|---|---|---|
| Stage 2 local atom-type supervision | Paired control vs atom-type CE weight 0.25 plus singleton mapping supervision; same parent, seed 42, BF16, two GPUs. Each arm first ran 80 updates, then resumed optimizer state for one complete 451-batch epoch. | Mapping Top-1: 46.80% → 47.66%; Top-4: 87.72% → 88.09%. But membership F1: 68.71% → 68.00%; local bond F1 with true atom set: 26.40% → 24.88%; global projected-edge F1: 23.47% → 22.84%. | Do not adopt. Slightly better first-choice mapping did not produce better edge evidence. |
| Mapping Top-K | Same one-epoch atom-type treatment checkpoint; inference-only Top-2/3/4 projection audit on the same 100 validation spectra. | Global projected-edge F1: Top-2 21.95%, Top-3 22.71%, Top-4 22.84%. Annotation-covered F1: 26.08%, 27.13%, 27.54%. Top-4 had the best F1; Top-3 traded recall for a small precision gain. | Keep Top-4. Top-1 was already rejected in the earlier pilot because recall collapsed. |
| Stage 3 projection/ranking loss | Two 80-update arms from the same Stage 2 treatment parent; projection presence/type weights 0.5, annotation-pair scope; ranking weight 0 vs 0.1. | Teacher-forced correction results were effectively identical. At t=300 each changed 5 pairs (3 fixed, 1 harmed, 1 still wrong); at t=100 each changed 1 pair and fixed it; t=20 changed none. | No evidence to adopt the ranking loss. This short pilot does not establish the full-stage training ceiling. |
| Paired final sampling | First 100 validation spectra; one candidate per spectrum; seed 42 and common random numbers; same final-step attempt budget (32), saved graph structures, MCES skipped. Base36 ran with `global_only`; fragment pilot used `cascade_supervised`. | Both had 0/100 exact hits, 67% validity, 35% formula match. Tanimoto@1 was 0.08375 for Base36 and 0.08368 for the fragment pilot. Generated graphs were identical on 88/100 spectra and differed on 12/100. | This one-candidate diagnostic is not the standard 100-candidate evaluation and cannot be compared with Base36 17/49/66. It shows no clear fragment gain. |

### Final graph edit audit

The 100 paired graphs were aligned to references by a type-constrained, reference-assisted diagnostic alignment; references were not provided to generation. Across all sampled graphs, 105 atom-pair labels differed: 50 moved from wrong to right, 46 from right to wrong, and 9 remained wrong, a net +4 pair corrections. Most of that apparent net gain came from outputs where at least one model did not produce an accepted structure.

Among the 29 spectra where both models produced accepted structures, only two graph pairs differed. Those 12 changed atom pairs contained 5 fixes and 7 harms (net −2); none changed an existing bond to a different bond order. Both models had zero exact InChIKey hits in this 100-spectrum, one-candidate screen. This is diagnostic only: reference-assisted alignment is optimistic, and one candidate per spectrum is too small a pool to estimate benchmark Top-k accuracy.

The edge-level output was `04_paired_generation/paired_structure_audit_100.json` (SHA-256 `c0d03f5b85a3b72679c8f4ba877a5820656c60636e86b5d0eb89e0b575bc274b`). Generated candidate files were `04_paired_generation/base36_fixed_config_100.json` (SHA-256 `fe04a175f8c9b6c1b75494c5963ce3bd40b9b6c94b784172fee46b349f2f8a07`) and `04_paired_generation/fragment_100.json` (SHA-256 `c7d6e64cc55e9fa16e4cce6de5ca1bda47799ca402d0bc161b9200b58b66dad7`). The server-side `fragment_opt_20261214_screen01/` output directory was removed on 2026-12-15 after preserving the findings and hashes in this record.

## Diagnosis

1. **Atom mapping is ambiguous.** On the one-epoch screen, Top-1 localization was about 47.7%, while the true atom was within Top-4 about 88.1% of the time. Pruning to Top-1 would discard too much recall.
2. **The local bond head is weak even with the true atom set.** Local bond F1 was about 25–26%, and bond-type accuracy on true local bonds was 24–26%. Therefore, mapping alone cannot explain the failure; the local bond labels/head also need attention.
3. **Projected support has poor precision.** For the atom-type treatment, global edge presence precision/recall was 15.05%/47.33%; within annotation-covered pairs it was 18.59%/53.05%. `edge_support` is accumulated mapping-weighted mass, not a calibrated probability that a parent atom pair is truly bonded.
4. **The corrector mostly changes bond presence, not bond order, in this tiny end-to-end screen.** The accepted-structure subset showed no bond-order changes and a small negative net edit count. The model has not demonstrated reliable single/double/triple/aromatic correction.
5. **More Stage 3 iterations alone are not yet justified.** The 80-update ranking screen barely changed logits, but the original full Stage 3 run also had nearly unchanged diffusion loss and low projection precision. Evidence quality and calibration should be fixed before spending on longer correction training.

## Next experiment proposal

Keep Base36 frozen and keep Top-4 mapping. First run a single controlled Stage 2 change that separates bond presence from bond type, reports per-class precision/recall and confusion across no-bond/single/double/triple/aromatic, and improves local bond F1 under oracle atom mapping. In parallel, calibrate projection reliability using mapping confidence, local-bond confidence, candidate margin, and independent-peak agreement; aggregate evidence so repeated weak hypotheses do not inflate support. Only if that evidence screen improves held-out diagnostic precision without collapsing recall should Stage 3 train a bounded, per-edge correction with an explicit no-harm term for Base36-correct edges. Evaluate at fixed sample budget with paired seeds and exact structure hits before considering joint fine-tuning.

This proposal was not launched. No screen change was adopted.

## Checkpoint cleanup

- Deleted every `.pt` pilot checkpoint under `checkpoints/decoders/fragment_opt_20261214_screen01/` after recording the result. Its remaining manifests, configs, validation diagnostics, paired JSON outputs, and edge-level audit were later removed with the whole directory on 2026-12-15; their summarized findings and output hashes remain in this record.
- In the original Stage 2 and Stage 3 directories, `best.pt`, `latest.pt`, and `last_epoch.pt` were byte-identical. Kept `latest.pt` for each stage and removed duplicate best/last/epoch/step copies. The retained Stage 2/3 SHA-256 values remain `bcd72e6c...eee1a6` and `ed9dbf64...57191d0` respectively.
- `checkpoints/decoders/fragment_fix/02_stage2/` and `checkpoints/decoders/fragment_pipeline_20261214_trust_gate_refinement/` contained no `.pt` weights, so those small metadata directories were left in place.
- Rechecked Base36 SHA-256 after cleanup: `25150b8a...5e41f9` (unchanged).
