# Fragment bond supervision and projection reliability

## Why this change

The 2026-12-14 staged run keeps Base36 intact and reports weak fragment guidance: the full-validation audit found projection-presence precision 0.152 and recall 0.326, with pair coverage 0.838. A previous oracle-aligned local audit reported bond F1 around 0.202 and bond-type accuracy around 17.3%. This pattern points to two separable failure modes: local predictions conflate whether a bond exists with which bond order it has, while cumulative projected support measures evidence volume and can become large even when mapping or bond evidence is unreliable.

The current run's detailed results remain in `fragment_pipeline_stage2_stage3_20261214_results.md` and `fragment_stage2_stage3_root_cause_analysis_20261214.md`.

## Changes implemented

### Stage 2: local bonds

- Replace the single five-class cross-entropy objective with two explicit terms.
- Bond presence uses binary BCE-with-logits, where the positive logit is `logsumexp(single,double,triple,aromatic) - no_bond`. Keep the existing positive/negative balancing coefficient at 0.5.
- Bond order uses cross-entropy over the four positive bond classes, only on true-bond pairs.
- The local bond objective is their equal mean, then receives the existing `fragment_local_bond_loss_weight=0.5` in the fragment objective. This avoids doubling its prior scale.
- Log the two losses separately. The local atom-type loss remains `0.0` and does not enter the default objective.
- The inference-only audit now writes the full five-class confusion matrix plus per-class precision and recall for no-bond/single/double/triple/aromatic. It also reports binary bond-presence metrics and a four-class bond-order matrix conditioned on both target and prediction being bonded.

### Stage 3: calibrated projection trust

For each parent-atom pair, compute separate bounded features:

- mapping confidence from the mapped endpoint probabilities;
- conditional local bond-order confidence;
- candidate margin from the best and second-best slot probabilities;
- cross-peak bond-order agreement, using pairwise cosine similarity between independent peak-level projected distributions;
- saturating coverage from the count of contributing peaks.

The trust gate consumes these signals alongside timestep, boundary, base uncertainty, projected-type uncertainty, and base-versus-fragment disagreement. It no longer receives raw cumulative support as its trust feature. The learned gate multiplier is trained through the Stage-3 diffusion objective; a hand-designed product of confidence features is reported for diagnosis but is not multiplied into the correction residual. This avoids imposing a fixed attenuation before the gate learns which signals predict useful corrections. Raw support remains available to the edge corrector as an evidence-volume feature; it is not treated as calibrated correctness.

The trust module stays opt-in in the general model defaults so existing Base36 and historical checkpoints keep their behavior. The new experiment snapshot explicitly enables it. Its learned multiplier initializes to one; confidence features are learned inputs, not a hand-set attenuation factor.

## Checkpoint inventory and cleanup

The server inventory contains Base36, the prior fully trained Stage 2/3 checkpoints, the new pilot checkpoints, the pretrained encoder pair, and MSAnchor baseline weights. The `fragment_opt_20261214_screen01` directory contains audit/configuration files but no model weights. `fragment_fix/02_stage2` and `fragment_pipeline_20261214_trust_gate_refinement` also contain metadata only. No unique checkpoint has been deleted. In the completed learned-trust pilot, `checkpoint_epoch2.pt` and `last_epoch.pt` had the same SHA-256 as `best.pt` and `latest.pt`; the two redundant copies were removed. Their hashes and paths are recorded in the server-side `04_diagnostics/redundant_checkpoint_cleanup.txt`. The distinct step checkpoint is retained for mid-epoch resume. Encoder `best.pt` and `latest.pt` have identical SHA-256 values but retain their separate best-model and resume roles. The prior pipeline checkpoints are retained because they are the trained comparison reference.

## Verification performed

- Python compile check and `git diff --check` passed.
- Synthetic Stage 2 loss forward/backward check passed and returned finite presence, type, mapping, and atom-type terms. Atom-type weight was zero in the check.
- Synthetic projection forward/backward check passed; each new confidence tensor was finite, bounded in `[0,1]`, symmetric, and had shape `[batch, atoms, atoms, 1]`.
- Synthetic calibrated correction forward check passed with the new 12-feature gate input.
- The local Windows environment lacks `omegaconf`, so a full config-driven model load was not available locally. Server-side config loading passed in `dexinliu_MSDiffusion`.
- The two-GPU pilot completed 100 Stage-2 batches from Base36. Stage 3 initially stopped on batch 1 because the square-root confidence factor had an infinite derivative at zero. The stage-2 checkpoint was retained; inputs were clamped and the Stage-3-only retry completed. The later comparison showed the fixed confidence product would attenuate too much, so it has been removed; the learned gate now uses the confidence features directly and is trained by the diffusion objective.
- The 100-batch Stage-2 pilot predicts no local bonds on the 100-record audit (presence precision/recall 0/0). On the same records and timestep, the prior fully trained Stage-2 checkpoint has local presence F1 0.265. This is evidence that the pilot checkpoint is undertrained; it cannot be used to judge the split objective's final quality.
- On the prior fully trained Stage-3 checkpoint, positive-support pairs have mean mapping confidence 0.174, local bond-order confidence 0.805, candidate margin 0.0057, cross-peak consistency 0.913, and heuristic confidence composite 0.173. On the short new pilot these means were 0.058, 0.567, 0.0019, 0.755, and 0.076. The pilot's projected presence precision/recall at the legacy support threshold were 0.193/0.008, so it is undertrained. The old checkpoint still has a tiny candidate margin, which is why hard-multiplying the confidence product would suppress correction too much; the implementation now leaves combination to the learned gate.
- A second two-GPU Stage-3-only pilot trained the learned trust gate for 100 batches from the same undertrained Stage-2 pilot. Its trust multiplier stayed near neutral (mean 1.006 on positive-support pairs). The 100-record audit remained at zero local-bond recall and projected bond-presence F1 0.015. This does not validate a quality gain: the upstream pilot supplied almost no positive bond evidence, so the gate had little useful signal to learn from.
- On the same 100 validation spectra at timestep 100, the previous fully trained Stage 2 local five-class confusion matrix (rows/columns: no-bond, single, double, triple, aromatic) was `[[209157,9292,71,0,17480],[14962,2719,10,0,95],[2332,93,444,0,4],[8,6,0,0,0],[8779,0,0,0,6570]]`. Its per-class precision/recall was no-bond 0.889/0.886, single 0.225/0.153, double 0.352/0.018, triple 0/0, aromatic 0.272/0.428; binary presence F1 was 0.265. Stage 3 changed that to `[[214719,9852,84,0,11345],[14844,2910,19,0,13],[2364,74,335,0,0],[10,4,0,0,0],[11709,5,2,0,3633]]`; per-class P/R was 0.881/0.910, 0.227/0.164, 0.250/0.014, 0/0, and 0.242/0.237. Local presence F1 fell to 0.211. Neither trained stage predicted triple bonds in this sample; double-bond recall was also near zero.
- Conditional bond-order classification on pairs where both target and prediction are bonded was much stronger than binary bond detection: Stage 2 confusion over single/double/triple/aromatic was `[[2719,10,0,95],[93,44,0,4],[6,0,0,0],[0,0,0,6570]]`; Stage 3 was `[[2910,19,0,13],[74,35,0,0],[4,0,0,0],[5,2,0,3633]]`. Most single/aromatic calls had high conditional precision/recall; doubles were only 0.312/0.321 recall and triples had no successful predictions. This conditional score must not be mistaken for accuracy over all local pairs: many true bonds are first missed by the presence decision.
- The prior 12-epoch Stage 2 run's training losses declined from epoch 1 to 12 (`L_fragment_graph` 10.436→3.393, local bond loss 1.199→0.956, mapping loss 2.974→1.831). Its 100-record inference audit still had presence F1 0.265, so the loss trend alone does not establish adequate generalization. Stage 3 ran 12 more epochs (global epochs 13–24); training projection loss declined 1.578→1.285, while training projection presence P/R at epoch 24 was 0.151/0.328 and pair coverage 0.798. These summaries plateaued around epochs 16–24. The phase log has no per-epoch validation metrics, so it cannot establish overfitting; the independent 100-record audit provides the comparable evidence above.
- In the projected parent space, prior Stage 2 had presence P/R/F1 0.151/0.485/0.231 and Stage 3 had 0.172/0.404/0.241. The Stage-3 projected five-class matrix was `[[17554,2024,0,0,2099],[763,302,0,0,23],[83,45,0,0,1],[2,1,0,0,0],[415,4,0,0,480]]`. This captures the central failure: projection recovers some bond recall but makes many false bond calls, and predicts no double/triple class in the projected graph.
- The separate final-edge teacher-forced audit on 100 validation spectra shows the correction barely changes the denoiser output: at timestep 300 it changed 5/23,796 pair argmaxes (3 fixed, 1 harmed); at timestep 100 it changed 1 pair (fixed); at timestep 20 it changed none. Projection/control and mapping-rank variants were nearly identical. This indicates weak correction leverage in the current Stage 3 path; it does not prove that a full candidate-generation Top-k evaluation will be unchanged.

## New experiment config

`config_snapshots/base36_fragment_bond_reliability_20261214.yaml` is a new snapshot derived from the staged Base36 recipe. It enables the calibrated trust gate and explicitly keeps `fragment_local_atom_type_loss_weight=0.0`; the historical 2026-12-13 snapshot is unchanged.

## Full Stage 2/3 run protocol

The full run is launched by `run_fragment_reliability_full_20261214.sh`; its output directory can be overridden with `FRAGMENT_RUN_DIR`. It uses the existing Base36 epoch-36 checkpoint and the fixed one-third NIST20 training split (28,842 spectra), seed 42, two visible GPUs, per-GPU batch 32 (global batch 64), BF16, AdamW, LR `2e-5`, warmup 1,000 updates, weight decay `1e-4`, gradient clipping 1.0, 4 data workers per GPU, and 8 prior workers. No Base36/encoder finetuning is included.

- Stage 2 trains the sparse fragment branch for epochs 1–12 from Base36. It freezes the Base36 diffusion and spectrum encoder, excludes projection losses, uses separate local bond-presence BCE and positive-only bond-order CE, and keeps atom-type mapping loss at zero.
- Stage 3 initializes from Stage 2 and continues global epoch numbering through epoch 24. It freezes the Base36 diffusion and spectrum encoder and trains the parent-mapping projections, peak-time gate, edge corrector, and learned trust gate using the projected presence/type objectives.
- Validation is not used for checkpoint selection. After each phase, a fixed 100-record validation evidence audit at timestep 100 is run for diagnosis only. After Stage 3, a fixed 100-record teacher-forced correction audit checks timesteps 300/100/20. The full 885-spectrum test is evaluated only after these checks, using the project's unified evaluator and preserving the all-885 denominator.
- The existing FRIGID-FT full-test reference is 85/107/119 on 885 spectra; strict improvement in all three hit counts requires at least 86/108/120. The current Base36 candidate-pool oracle is 85/885, so exceeding FRIGID requires the fragment path to increase exact-structure coverage, not just reorder the existing pool. This is a target, not a promised outcome.

## Interpretation limits

These changes address concrete measurement and reliability problems; they do not establish that either module will improve Top-k accuracy. The next run should compare the new stage-2 class metrics and stage-3 correction audit against the saved prior run before scaling to a full 885-spectrum test. Keep the Base36 checkpoint and 17/49/66 result as the fixed reference.

## 2026-12-14 staged-run correction and audit update

The full run was stopped at the user's direction to require a small-scale gate before committing to long Stage 2/3 training. It used GPUs 0 and 1 and started from the fixed Base36 checkpoint, but Stage 2 was interrupted at checkpoint epoch 7, global step 3400, batch 236 of the next epoch. Its `latest.pt`, step checkpoints, and epoch metrics are retained under `checkpoints/decoders/fragment_reliability/02_stage2/`; Stage 3 did not start. The launcher recorded a failed Stage 2 status because it received SIGTERM; this was an intentional stop, not a training exception.

There was already an earlier 100-update pilot in `checkpoints/decoders/fragment_bond_reliability_20261214_pilot/`. Its Stage 2 checkpoint predicted no positive local bonds on the 100-spectrum diagnostic (presence precision/recall/F1 all zero), so the pilot was too short to establish whether the revised objective works. The learned-trust Stage 3 pilot inherited that absent positive local signal and did not test the gate meaningfully.

The first 100-spectrum diagnostic of the interrupted step-3400 checkpoint reported local presence P/R/F1 = 0.273/0.107/0.151 under the old five-class argmax decision, with double/triple recall zero. This is below the prior fully trained Stage 2's reported presence F1 of 0.265; however, that comparison exposed an audit bug: presence was derived from five-way argmax even though training has a separate aggregate presence logit. The audit now reports (a) five-class confusion and per-class precision/recall, (b) binary presence confusion, precision, recall, and F1 from `logsumexp(bond-order logits) - no-bond logit >= 0`, and (c) bond-order confusion and per-class precision/recall over true bonded pairs, independent of the presence decision. The legacy order metric restricted to pairs predicted positive is retained under an explicitly named legacy field. Therefore the old step-3400 presence figures are historical and must not be compared to the new binary-presence metric until recomputed with the revised audit.

The next screening step is an inference-only 100-record audit on the retained step-3400 checkpoint using this corrected diagnostic. No additional training is started until that result is reviewed. The existing full-run launcher remains a full protocol, not the next screening command.

The corrected audit has now been run on the interrupted step-3400 checkpoint and, for a matched reference, on the saved prior fully trained Stage 2 and Stage 3 checkpoints. All use the same first 100 validation spectra, timestep 100, and seed 42. Results:

| Checkpoint | Separate presence P/R/F1 | Bond-order accuracy on true bonds | Double-bond recall | Triple-bond recall | Projected-global presence F1 |
|---|---:|---:|---:|---:|---:|
| Prior trained Stage 2 | 0.255 / 0.349 / 0.295 | 0.886 | 0.184 | 0.000 | 0.231 |
| Prior trained Stage 3 | 0.232 / 0.249 / 0.240 | 0.866 | 0.205 | 0.000 | 0.241 |
| New interrupted Stage 2, step 3400 | 0.274 / 0.137 / 0.183 | 0.886 | 0.078 | 0.000 | 0.221 |

For the interrupted checkpoint, conditional order P/R was single 0.863/0.929, double 0.770/0.078, triple 0/0, aromatic 0.915/0.967. Thus the order head recognizes single/aromatic bonds well when evaluated on true bonded pairs, while the separate bond-presence decision has low recall and the double/triple classes remain weak. The prior trained Stage 3 improves projected-global F1 only slightly over its Stage 2 parent while reducing local presence F1 and mapping top-1 localization from 0.462 to 0.293; this is not enough evidence to justify another long Stage 3 run.

On positive-support pairs, the interrupted Stage 2 checkpoint has mean mapping confidence 0.210, local bond confidence 0.809, candidate margin 0.0145, cross-peak consistency 0.927, support coverage 0.970, and diagnostic composite 0.194. The low mapping confidence and especially small candidate margin support using a learned trust gate rather than raw support, but this Stage 2 checkpoint does not include a trained Stage 3 trust gate, and the summary statistics alone do not prove calibration.

The interrupted run was not completed and did not produce a new test-set accuracy. No claim of improvement over Base36 or FRIGID is made. Full 12+12 training remains deferred.

The diagnostic also reports a fixed presence-logit threshold sweep from -4 to +4, labeled diagnostic-only. It is used to check whether low recall is mainly a decision-threshold issue; it does not select or apply a test-time threshold. On the 100-spectrum slice, the interrupted Stage 2 checkpoint's default-threshold presence F1 was 0.183, while its best grid point was 0.296 at threshold -1.0 (P/R 0.193/0.638). The prior fully trained Stage 2 reached F1 0.295 at threshold 0 and 0.297 at -0.5; prior Stage 3 reached 0.240 at threshold 0 and 0.266 at -0.5. These validation-slice optima are diagnostics only and cannot be treated as a selected operating threshold.

A bounded Stage 3 micro-pilot was then run from the Stage 2 epoch-7 boundary checkpoint (step 3164), for 100 updates only, on both GPUs. Its resulting step-3264 checkpoint was audited on the same 100 validation spectra and a 100-spectrum teacher-forced correction audit:

- Separate presence at threshold 0 changed from source Stage 2 P/R/F1 0.265/0.203/0.230 to Stage 3 pilot 0.269/0.206/0.234; projected-global F1 changed 0.223→0.226. This is a small difference, not evidence of a meaningful gain.
- Conditional bond-order accuracy was 0.886→0.885; double-bond recall was 0.100→0.075 and triple-bond recall stayed 0. The gate did not solve local bond-order coverage.
- The learned trust scale averaged 1.0066 on positive-support pairs, nearly neutral after 100 updates. Teacher-forced correction changed 6/23,796 pairs at t=300 (4 fixed, 1 harmed; wrong pairs 1841→1838), 1 at t=100 (1 fixed; 262→261), and 0 at t=20. This remains weak correction leverage.
- The Stage 3 pilot's best grid F1 was 0.298 at threshold -0.5, only 0.001 above the Stage 2 epoch-7 boundary's 0.297 at the same threshold. Because both are the same validation slice, do not interpret that as a model-selection win.

The micro-pilot does not justify scaling to 12 Stage 3 epochs. The next action is to use a separately defined calibration/training screen for the presence head and projection gate, with fixed diagnostic metrics and a strict short-run stop gate before any long run.

## Trust-feature correction before the next micro-pilot

Code inspection after the micro-pilot found a feature-definition mismatch: `edge_local_bond_confidence` was the maximum bond-order probability after normalizing only over positive bond types. It therefore measured conditional bond-order certainty, not whether a bond existed. The trust gate also received supporting-peak coverage in that feature slot, while no explicit local presence probability reached the gate. This can let a confident order prediction appear reliable even when the separate presence classifier is uncertain.

The correction keeps the gate input width unchanged for checkpoint compatibility, but gives its existing local-confidence slot a joint score: the maximum joint probability among the four bond classes, averaged over mapped evidence including no-bond mass. A separate `edge_local_bond_presence_confidence` is passed to the gate in place of supporting-peak count; supporting-peak coverage remains available in diagnostics. Conditional order confidence is retained separately as `edge_local_bond_type_confidence`. The audit reports all three quantities. Raw cumulative support remains an evidence-volume input to the existing corrector, but is not used as the gate's trust score.

The next experiment was a 100-update Stage 3 micro-pilot from the retained Stage 2 epoch-7 boundary checkpoint, followed by the same 100-record evidence and teacher-forced audits. It was compared with the immediately preceding 100-update Stage 3 pilot. Results:

- With the corrected feature semantics, Stage 2 positive-support pairs averaged mapping confidence 0.203, presence confidence 0.407, joint local-bond confidence 0.331, conditional order confidence 0.806, margin 0.0174, and cross-peak consistency 0.927. This confirms why the old `0.806` “local bond confidence” overstated reliability: it represented conditional order confidence only.
- After 100 Stage 3 updates, local presence P/R/F1 at threshold 0 was 0.269/0.206/0.234, projected-global F1 was 0.226, and conditional bond-order accuracy was 0.885. The stage-2 source had local presence P/R/F1 0.265/0.203/0.230 and projected-global F1 0.223. These are small differences.
- The learned trust multiplier still averaged 1.0066 on supported pairs. Teacher-forced corrections changed 6/23,796 pairs at t=300 (4 fixed, 1 harmed), 1 at t=100 (1 fixed), and none at t=20. The corrected feature semantics did not produce a measurable change after 100 updates.

To distinguish insufficient update count from a weak learning signal, the same pilot will be extended to one epoch's total of 452 updates (352 more updates) and audited again. This remains a short diagnostic run; no 885 test evaluation or full 12-epoch Stage 3 run is started. If the trust multiplier remains near neutral and correction impact remains negligible after the extension, the learned-gate formulation will be revised rather than scaled up.

## 2026-12-14 452-update Stage 3 extension and corrected-environment audit

The Stage 3 extension completed on GPUs 0 and 1: 352 additional updates, 452 cumulative updates from the Stage 2 epoch-7 boundary, ending at global step 3616. It did not run validation for checkpoint selection and did not run the 885-spectrum test. Artifacts are under `checkpoints/decoders/fragment_reliability/03_stage3_pilot_jointpresence_extend_to452/`.

The first attempts to rerun the audits did not execute successfully: importing SciPy picked up the user-site NumPy 2.2.6 instead of the Conda environment's NumPy 1.23.0, and direct `python src/audit_*.py` invocation failed to resolve the project `src` package. The audits below were rerun successfully with `PYTHONNOUSERSITE=1` and `python -m src...`; output is retained under `checkpoints/decoders/fragment_reliability/04_diagnostics/step452_envfix/`. This was an audit-launch issue, not a training failure.

The same 100 annotated validation spectra, seed 42, timestep 100 were used for raw Stage 2 (`02_stage2/latest.pt`), the 100-update Stage 3 checkpoint, and the final 452-update Stage 3 checkpoint:

| Checkpoint | Local bond presence P/R/F1 at threshold 0 | Mapping Top1 / Top4 | Unmatched mapping fraction | Projected-global presence P/R/F1 | Annotated-covered projection P/R/F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Raw Stage 2, ~7.5/12 epochs | .274/.137/.183 | .417/.856 | .263 | .142/.491/.221 | .175/.541/.264 |
| Stage 3, 100 updates | .269/.206/.234 | .405/.859 | .303 | .146/.500/.226 | .178/.551/.269 |
| Stage 3, 452 cumulative updates | .265/.201/.229 | .381/.843 | .342 | .157/.417/.228 | .190/.468/.270 |

Conditional bond-order accuracy on true local bonds is .886/.885/.880 for the three checkpoints. On projected-global positive pairs it is .425/.427/.362; on annotation-covered projected pairs it is .471/.473/.408. Projection outside annotated coverage is much weaker (final F1 .136). Thus the local bond head is conservative at the default zero threshold, mapping quality is imperfect, and projected evidence is noisy—especially outside annotated coverage. The 452-update extension gives only a +.002 projected-global F1 over the 100-update pilot, while local presence F1, mapping localization, and projected recall decline. More Stage 3 updates alone are not a justified fix.

The final Stage 3 presence-threshold scan is diagnostic only: at threshold 0, P/R/F1=.265/.201/.229; at -0.5, .219/.449/.294; at -1, .118/.679/.287. This shows substantial decision-calibration sensitivity, not proof that threshold changes improve molecule-generation accuracy; no threshold was changed or selected.

The final teacher-forced correction audit on the same 100 spectra found: at t=300, 13/23,796 pair argmaxes changed (7 fixed, 4 harmed; wrong 1841→1838); at t=100, 4 changed (3 fixed, 1 harmed; 262→260); at t=20, 1 changed and it was harmed (wrong 15→16). This confirms that Stage 3 currently has very weak leverage on the denoiser's bond decisions.

### Current diagnosis and next gate

1. Stage 2 is incomplete: its 12-epoch plan stopped at epoch 7 plus 236 batches (global step 3400, about 7.5/12 epochs). The raw Stage 2 checkpoint is not evidence of a fully trained fragment branch.
2. The clearest measured weaknesses are local bond-presence under-recall at the default decision boundary, imperfect atom mapping/localization (Top1 .417, Top4 .856, unmatched fraction .263 at raw Stage 2), and broad/noisy projection (global presence precision .142, versus recall .491).
3. Stage 3's corrector barely changes denoiser argmaxes even after 452 updates. Scaling the same Stage 3 recipe is unlikely to address the measured bottleneck.
4. These audits localize failure to fragment bond-presence/mapping and the projection-to-corrector interface; they do not yet prove which single component causes the largest loss in final candidate accuracy. The next experiment should be a bounded, controlled screen that separates presence-logit calibration from mapping/projection quality, while keeping the Base36 checkpoint fixed. No 885 test evaluation should be launched until that small screen shows a measurable improvement.

## 2026-12-14 completed Stage 2 and Stage 3 pilots from the full Stage 2 source

The interrupted Stage 2 checkpoint was resumed from its preserved step-3400 checkpoint and completed the configured 12 epochs, ending at global step 5424. The source snapshot remains `checkpoints/decoders/fragment_reliability/02_stage2/checkpoint_step_00003400.pt`; the completed checkpoint is `02_stage2/latest.pt`. Both GPUs were used, per-GPU batch 32, seed 42. No validation checkpoint selection or 885 test was run.

On the same 100 validation spectra, seed 42, timestep 100, completing Stage 2 improved local bond-presence F1 from .183 to .211, mapping Top1/Top4 from .417/.856 to .438/.879, and projected-global F1 from .221 to .232. This is real but modest progress; it does not establish a final-accuracy gain.

A Stage 3 pilot was then initialized from the completed Stage 2 weights with a fresh optimizer for 100 updates. A same-stage continuation extended it to 452 cumulative updates. The same diagnostic protocol gave:

| Checkpoint | Local presence F1 | Mapping Top1 / Top4 | Projected-global presence F1 | Annotation-covered projection F1 |
| --- | ---: | ---: | ---: | ---: |
| Completed Stage 2, 12 epochs | .211 | .438 / .879 | .232 | .273 |
| Stage 3, 100 updates | .209 | .423 / .880 | .234 | .274 |
| Stage 3, 452 updates | .206 | .397 / .855 | .225 | .264 |

The Stage 3 100-update pilot changes the projection metrics only marginally. Extending the same recipe to 452 updates lowers the measured projection and mapping metrics on this diagnostic slice; it is not evidence to run the full 12-epoch Stage 3 unchanged. Its training objective falls from 1.236 to 1.161 while training projection-presence recall falls from .387 to .297, consistent with the observed increasingly conservative projection rather than useful recall growth.

The new diagnostic reports exact bond-class precision in ascending confidence quintiles, restricted to projected-positive edges. For completed Stage 2, local bond-presence confidence rises from .051 in Q1 to .223 in Q5, joint local-bond confidence from .047 to .225, and cross-peak consistency from .067 to .168; mapping confidence is only weakly ordered (.126 to .150), while candidate margin is not monotonically useful. The learned trust scale is strongly ordered for the Stage 3 pilot: exact bond-class precision is .011/.075/.137/.190/.262 from Q1 to Q5 after 100 updates, and .004/.012/.081/.208/.392 after 452 updates. Thus the trust gate can rank projected-positive edges by correctness, but the edge corrector has not converted this into broad, reliable argmax changes.

The 452-update teacher-forced audit on 100 validation spectra found at t=300: 13/23,796 pairs changed, 7 fixed and 3 harmed (wrong 1841→1837; NLL sum 6266.202→6263.174); at t=100: 5 changed, 3 fixed and 2 harmed (wrong 262→261; NLL 920.478→917.438); at t=20: 1 changed and harmed (wrong 15→16; NLL 65.763→63.431). The small average NLL decrease does not amount to a strong or consistent edge-accuracy gain.

The previously rejected `correction_error_focus_weight=0.2` loss is not being revived. A separate no-harm objective was tested with `correction_no_harm_weight=0.1` for 100 updates from the completed Stage 2 checkpoint, with a fresh optimizer and two GPUs. It applies KL preservation only to supported pairs where Base36 is correct but the projected fragment class is wrong.

The same 100 validation spectra show no measurable gain over the 100-update Stage 3 pilot without no-harm:

| Audit timestep | No-harm off: changed / fixed / harmed; wrong after | No-harm on: changed / fixed / harmed; wrong after |
| --- | ---: | ---: |
| 300 | 7 / 5 / 1; 1837 | 6 / 4 / 1; 1838 |
| 100 | 2 / 1 / 1; 262 | 2 / 1 / 1; 262 |
| 20 | 0 / 0 / 0; 15 | 0 / 0 / 0; 15 |

The no-harm term averaged `1.06e-5`, with about 1,685 protected pairs per sample. Its small value and unchanged edge outcomes mean it did not materially alter training or correction behavior. The no-harm pilot is retained as a negative result; its weight remains opt-in and the default stays zero. Checkpoint metadata records `lr_policy.warmup_steps=5` for these bounded runs: the configured 1,000-step warmup was automatically shortened by `train.py` for the pilot budget, so warmup did not explain the weak correction. At 100 updates, the RMS parameter change from Stage 2 was `4.2e-4` for `edge_corrector` and `2.1e-4` for `correction_trust_gate`; at 452 updates it was `2.13e-3` and `5.23e-3`, respectively. The corrector is learning, but the learned changes still produce very few argmax flips.

### Next controlled screen: singleton mapping supervision

The full Stage 2 config currently disables `fragment_mapping_singleton_loss_enabled`. In the existing loss implementation, one-atom fragment mappings are therefore omitted from direct mapping cross-entropy even though their parent atom is known. This is a targeted gap for the measured weak mapping localization (Top1 `.438`, Top4 `.879`). The next experiment isolates this factor:

1. Start both arms from the exact completed Stage 2 checkpoint `02_stage2/latest.pt` (global step 5424), resetting optimizer state in each arm.
2. Run a matched one-epoch continuation (452 updates) on both A800 GPUs with seed 42, per-GPU batch 32, unchanged fragment model and all other loss weights. Arm A keeps singleton mapping supervision off; arm B enables only `fragment_mapping_singleton_loss_enabled=true`.
3. Keep validation out of training and model selection. After each arm, run the same 100-record, timestep-100 post-forward evidence audit and compare mapping Top1/Top4, unmatched fraction, local bond-presence F1, and projected-global/annotation-covered metrics.
4. If the singleton arm improves mapping and does not degrade local bond or projection quality, use it in a clean Stage 2 retrain from the frozen Base36 parent, then evaluate a bounded Stage 3 screen. If it does not, reject the change and inspect local bond supervision or projection calibration next. Do not launch the 885 test or full Stage 3 based on a single unpaired metric.

The paired run command is saved in `experiment_records/run_fragment_singleton_mapping_screen_20261214.sh`. It writes checkpoints and audit JSON under `checkpoints/decoders/fragment_reliability/`; stdout is discarded and no `logs/` directory is created. Existing Base36, Stage 2, and Stage 3 checkpoints remain untouched.

## 2026-12-15 singleton-mapping screen result

Both one-epoch arms completed on GPUs 0 and 1, each with 452 updates, seed 42, per-GPU batch 32, and a fresh optimizer initialized from the same Stage 2 global-step-5424 checkpoint. The control kept singleton mapping supervision off; the treatment enabled only `fragment_mapping_singleton_loss_enabled=true`. Training throughput was 40.36 versus 40.66 samples/s; peak allocated memory reported by training was 25.34 GB in both.

On the same 100 validation records at timestep 100:

| Metric | 12-epoch Stage 2 source | 13-epoch matched control | Singleton-map treatment | Treatment minus control |
| --- | ---: | ---: | ---: | ---: |
| Mapping Top1 | .4375 | .4263 | .4271 | +.0008 |
| Mapping Top4 | .8794 | .8856 | .8855 | -.0001 |
| Unmatched mapping fraction | .2743 | .2932 | .2933 | +.0001 (worse) |
| Local bond-presence F1 | .2106 | .2347 | .2378 | +.0031 |
| Projected-global presence F1 | .2318 | .2346 | .2351 | +.0005 |
| Annotation-covered projection F1 | .2733 | .2754 | .2756 | +.0002 |

The one-epoch continued training raised local presence F1 in both arms, but singleton supervision did not improve mapping localization beyond the matched control. The Top1 difference is negligible, Top4 is unchanged, and unmatched mass is unchanged. **Reject singleton-only supervision as a demonstrated mapping fix; do not launch a full Stage 2 retrain with this option enabled.** These are diagnostics on 100 records, not final structure accuracy or evidence of beating FRIGID.

## 2026-12-15 projected-edge ranking paired pilot result

The paired Stage 3 screen completed from the same completed Stage 2 checkpoint (`02_stage2/latest.pt`, global step 5424). Both arms used seed 42, two GPUs, per-GPU batch 32, a fresh optimizer, and 452 updates; the only changed setting was `projected_edge_ranking_loss_weight` (control 0.0, treatment 0.1). The resolved Stage 3 configuration and run command are retained in the run directories and `experiment_records/run_fragment_projection_ranking_screen_20261215.sh`.

The same first 100 validation spectra were used for post-training diagnosis at timestep 100:

| Metric | Control, ranking 0.0 | Treatment, ranking 0.1 | Difference |
| --- | ---: | ---: | ---: |
| Local bond-presence F1 | .20448 | .20461 | +.00013 |
| Mapping Top1 / Top4 | .40078 / .85655 | .40211 / .85929 | +.00133 / +.00274 |
| Unmatched mapping fraction | .3308 | .3295 | -.0013 |
| Projected-global precision / recall / F1 | .151 / .406 / .22602 | .157 / .413 / .22751 | F1 +.00149 |
| Annotation-covered precision / recall / F1 | .18640 / .45195 / .26394 | .18576 / .45584 / .26396 | F1 +.00002 |
| Annotation-uncovered F1 | .14041 | .14581 | +.00540 |

The paired teacher-forced correction audit compared both checkpoints on the same 100 spectra and noise draws at timesteps 300, 100, and 20. Both arms made the same discrete edge changes at every timestep:

| Timestep | Changed / fixed / harmed | Wrong edges, base → corrected | NLL sum, base → corrected |
| ---: | ---: | ---: | ---: |
| 300 | 14 / 8 / 4 | 1841 → 1837 | 6266.202 → 6262.988 (control); 6262.992 (treatment) |
| 100 | 5 / 3 / 2 | 262 → 261 | 920.478 → 917.343 (control); 917.342 (treatment) |
| 20 | 1 / 0 / 1 | 15 → 16 | 65.763 → 63.575 (control); 63.573 (treatment) |

**Conclusion:** ranking weight 0.1 produces a very small aggregate evidence-score change and does not improve the corrector's discrete edge decisions; at timestep 20 it still harms one edge. This is not enough evidence to continue or fully retrain Stage 3 with the ranking loss enabled. Keep the default ranking weight at zero. The result is a 100-spectrum diagnostic, not a final molecular-generation score and not evidence of beating FRIGID. No 885-spectrum evaluation was run.

## Gold-fragment oracle diagnostic (completed 2026-12-15)

The planned 300-spectrum paired validation diagnostic completed with Base36 at 0/13/17 and gold-fragment oracle at 1/13/15 (Top-1/5/10). The exact candidate-pool oracle rose only from 23/300 to 25/300; paired Top-10 transitions favored Base36 3 to 1. A follow-up teacher-forced edge audit with the same 300 annotations found only 13/18 fixes/harm at t=300, 7/3 at t=100, and 0/2 at t=20; mean probability movement was at most 0.001 TV per pair. The oracle annotations covered about 134 pairs per spectrum, but the current interface used only about 16 positive-bond pairs and discarded about 118 known no-bond pairs. This confirms both weak downstream correction and an explicit loss of local evidence. Full metrics, paired transitions, artifact hashes, and interpretation are in `experiment_records/fragment_oracle300.md`. This deliberately label-informed diagnostic is not a benchmark score and must not be used for final model selection.
