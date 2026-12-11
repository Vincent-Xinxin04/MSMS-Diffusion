# Static audit of fragment supervision semantics (2026-12-12)

**Status: source-level audit only.** No training, inference, test-set selection, or checkpoint change was performed for this note. The current MSAnchor inference remains the active GPU job.

## Finding

The annotation pipeline produces *in-silico fragment hypotheses matched to observed peak masses*. It does not certify that a matched structure is the experimentally observed ion or that one candidate is uniquely correct. The v7 annotation output explicitly marks `coverage_is_not_annotation_accuracy_or_verified_chemistry=true` and `candidate_rank_is_not_a_probability=true` (`data_processing/annotate_icicle_msms.py`). Its hypotheses are enumerated from the reference molecular graph and include configurable cleavage/event expansions; exact-mass agreement and occurrence/topology checks are evidence, not experimental fragment identification.

## How the current loader and loss handle ambiguity

- `FegDiffDataset._mapping_groups` (`src/datasets/fegdif_dataset.py`) retains candidate occurrences that map to valid parent atom indices. The run config caps this at 16 candidates per peak and 16 mappings per candidate; the loss uses at most 4 mappings per candidate. Candidate ordering is not converted into a calibrated probability.
- Source mapping utilities explicitly distinguish symmetry ambiguity and truncated occurrence searches. Multiple mappings therefore need not imply multiple distinct fragment structures; they can be equivalent atom mappings of the same structure.
- `fragment_relation_loss` (`src/models/fragment_relation_encoder.py`) forms a marginal objective over retained candidate/mapping choices with `logsumexp`, instead of selecting one candidate as a hard label. Its composite prior uses mass error, occurrence completeness, topology compatibility, and mapping count. This reduces the effect of some weak hypotheses, but the prior is heuristic and does not estimate annotation correctness.

## Remaining reliability gaps in the active run config

- `fragment_supervision_exclude_precursor: false`: precursor-graph hypotheses can contribute fragment supervision even though they are not product fragments.
- `fragment_peak_presence_loss_weight: 0.0`: peaks with no retained hypothesis do not receive an explicit negative-presence loss. Lack of a match is therefore not taught as evidence that a peak has no fragment explanation.
- `fragment_mapping_loss_weight: 0.0`: there is no direct supervised loss tying each local fragment slot to its parent atom; mappings are handled through the current marginal/projection paths.
- `projected_edge_presence_loss_scope: projected_pairs`: an annotated true parent edge with no predicted support can be omitted from the presence loss. This may preserve a support-recall blind spot; unknown pairs must not be re-labelled as negatives.
- Annotation metadata can report incomplete or truncated occurrence search. Candidate-rank order is not a probability and should not be used as a confidence score by itself.

## Evidence and next gate

The relevant run config is `experiment_records/config_snapshots/base36_fragment_peak_async_20261210.yaml`; the annotation schema and reliability caveats are implemented in `data_processing/annotate_icicle_msms.py`; candidate/mapping ingestion and marginal loss are in `src/datasets/fegdif_dataset.py` and `src/models/fragment_relation_encoder.py`.

This audit does not establish how often hypotheses are correct in the training split or whether a particular change improves validation. Before any new fragment experiment, first finish the already-running MSAnchor test evaluation, then complete the locked current-fragment report and paired Base36 analysis. Only after that should one uncertainty-handling change be predeclared and screened on validation with fixed candidates; test must not select the change.
