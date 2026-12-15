# Stage-2 direct parent-edge supervision screen (2026-12-15)

## Question

Does training the fragment branch against parent-graph edge labels during
Stage 2 improve the quality of projected evidence that Stage 3 consumes?
The motivating gap is that the registered Stage-2 run saved
`projected_edge_presence_loss_weight: 0.5` and
`projected_edge_type_loss_weight: 0.5`, but did not call the projection loss
(`compute_projection=False`). Stage 3 therefore had to learn this signal later.

## Change under evaluation

Add the opt-in config switch
`model.fragment_stage2_projected_edge_supervision_enabled` (default `false`).
When enabled in `fragment_pretrain`, the local fragment predictions are mapped
to the parent graph and directly supervised for projected bond presence and
bond type. Presence targets use only `annotation_pairs`; atom pairs outside an
annotated mapped fragment remain unobserved. Ranking loss remains zero. The
Base36 diffusion model, spectrum encoder, and edge corrector stay frozen.

For sparse batches, projected evidence is pooled by spectrum before calculating
the projection loss. Evidence probabilities are weighted by the same total
support used by `map_to_parent` for normalization; positive, negative, and
total support accumulators are pooled separately. With the feature disabled,
the existing sparse Stage-2 path remains unchanged.

## Paired screen protocol

- Source: `checkpoints/decoders/fragment_reliability/02_stage2/latest.pt`,
  SHA-256 `a0be4e94b29f5eb6c864e286f1189fd46d9c1d1c6643320bb720b2fd2984d87c`;
  source metadata: Stage 2 epoch 12, global step 5424.
- Dataset: existing NIST20 third-subset training annotations; seed 42.
- Arms: control keeps the new switch off; treatment enables it. Both use the
  saved projected presence/type weights (0.5/0.5), `annotation_pairs` scope,
  zero ranking weight, same initialization, optimizer reset, one additional
  epoch, BF16, and matched batch size / loader settings.
- Run both arms concurrently, one A800 80-GB GPU per arm. Batch size 64 per
  process preserves the previous Stage-2 global batch of 64; warmup is 50
  steps so the short screen reaches the configured learning rate during the
  epoch. If this batch does not fit, retry both arms at 32 and record that
  deviation before interpreting the pair.
- No validation checkpoint selection and no 885-spectrum test evaluation.
  After training, run the existing no-gradient fragment evidence audit on the
  same first 100 validation spectra for both arms.
- Preserve both checkpoints and audit JSON under
  `checkpoints/decoders/fragments/stage2proj/{control,treatment}`.

## Decision gate

Compare projected annotation-covered presence precision/recall/F1, projected
bond-type accuracy and five-class confusion, local bond presence/type metrics,
mapping Top-1/Top-4, collision/unmatched rates, plus training projection-loss
activation and coverage. Continue to a bounded Stage-3 screen only if treatment
shows an actual projected-evidence gain without a material local-bond or
mapping regression. A one-epoch screen is directional; it does not establish
full-stage convergence or final molecular Top-k accuracy.

## Status

Implementation passed local and server `py_compile` checks and was pushed in
commit `495fb2a` on `main`; the server pulled that commit before launch. Both
arms started from epoch 12 / step 5424 and wrote their phase-start diagnostics.
At the last successful remote observation, both had checkpointed through step
5700 and the control run was at about 77% of the added epoch. The treatment was
launched with `nohup`; the control remained attached to the original SSH
session. The SSH connection then reset and repeated reconnects timed out, so
current process state and completion are unverified. No validation audit,
paired end metrics, checkpoint hashes, or final decision are available yet.
On reconnect, inspect the existing PIDs and run directories first; resume only
an incomplete arm from its newest valid checkpoint. Do not relaunch or
overwrite either arm without checking its state.
