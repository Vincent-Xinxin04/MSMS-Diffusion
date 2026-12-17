# Validation annotation field scan (2026-12-17)

Scope: full validation file `data/Processed data/NIST20_third_subset/annotation_data/validation_annotation.jsonl.gz` (876 rows, 19,396,278 bytes) and first 1,000 rows of the 611 MiB training file for schema discovery only. This is a read-only data audit, not a relabeling operation.

## Record and label coverage

- Validation records: 831 `ok` (mass check `mass_consistent`), 33 `unsupported_precursor_isotope_variant`, 12 `error` (6 enumeration timeout, 6 `KeyError: 'H'`). Thus 45/876 (5.14%) rows have no usable `ok` annotation under this pipeline.
- Source-to-SMILES atom mapping status among the 831 `ok` rows: 567 `ambiguous_symmetry` (68.23%), 263 `unique` (31.65%), 1 `mapping_search_truncated` (0.12%). Symmetry alternatives must be treated as equivalent mappings rather than a single arbitrary atom index assignment.
- Across `ok` rows: 29,185 selected peaks, 9,162 fragment-matched peaks (31.40%), 483 precursor-only peaks, 19,540 unmatched peaks (66.96%). Any-candidate peak coverage is 9,645/29,185 = 33.05%.
- Across 831 `ok` rows, mean per-spectrum peak coverage is 33.27% (median 33.33%). Mean selected-intensity coverage is 38.16% (median 32.24%). Mean intensity coverage including precursor candidates is 57.79% (median 60.64%). These are annotation-search coverage measures, not model accuracy.
- Retained hypotheses: 57,480 total, including 56,997 fragment and 483 precursor hypotheses. Candidate occurrence search is reported complete for every retained hypothesis (57,480/57,480); no peak had a truncated or incomplete occurrence search in this validation file.
- Evidence tier counts: 56,312 direct subgraph hypotheses, 1,157 local transfer-rule hypotheses, 5 motif-supported rearrangement hypotheses, 6 explicit multimer precursor hypotheses. Candidate ranking is explicitly not a probability (`candidate_rank_is_probability=false` for all retained candidates).
- Candidate structure status: 56,312 `topology_subgraph_only`, 1,162 `rdkit_sanitized`, 6 `multimer_aggregate_mass_only_graph_not_explicitly_modeled`. A mass/topology-compatible candidate is therefore not synonymous with an experimentally verified fragment structure.
- Molecule flags in valid rows include `upstream_edge_not_strictly_depth_increasing` on 677 records, `charged_structure_upstream_does_not_correct_ion_mass` on 40, and `above_750_Da_paper_training_range_no_enum_mass_filter_applied` on 12.

## Relevant fields

Each annotation row includes `status`, `domain`, `precursor_ion_hypothesis`, `product_ion_hypotheses`, `precursor_mass_check`, source atom-mapping status, `peak_annotations`, `coverage`, `fragment_generation`, and the source `original_record`.

Each peak provides measured m/z and intensity, matching/search status, candidate counts, and a `candidates` list. Candidate records include formula/ion hypotheses, mass error/tolerance, evidence tier, candidate role, fragment SMILES, `is_topology_compatible`, representative atom indices, `candidate_occurrences` with atom mappings and internal/boundary bonds, occurrence completeness, and rank/probability flags. These fields support separate audits of candidate generation, local graph labels, mapping alternatives, and eventual projected-bond quality.

Important semantics: `coverage_is_not_annotation_accuracy_or_verified_chemistry=true`; `candidate_rank_is_not_a_probability=true`. Direct subgraph candidates derive from the known parent graph and formula/mass filtering. They provide plausible structural supervision, but should not all be interpreted as independently verified fragmentation products.

## Immediate diagnostic implications

1. Separate the 45 non-`ok` validation rows from model errors. Report metrics on the 831 eligible rows and separately report coverage on all 876.
2. For the 19,540 unmatched peaks, distinguish true negative labels from “no candidate found under current search budget.” The latter must not be trained as a confident no-fragment/no-bond target.
3. Score symmetry-equivalent atom mappings as alternatives. Do not penalize a correct mapping for choosing a different equivalent atom labeling.
4. Report fragment-candidate coverage, local graph precision/recall/F1, full graph exact, mapping atom-set F1/exact, and projected bond precision/recall/NLL separately. No single proxy should stand in for final molecule pool/Top-k hit rates.
5. Current Stage B three-epoch paired run is in progress; this scan does not alter its inputs or labels.

## Scope caveat

The train-file schema was inspected on its first 1,000 rows, not fully distribution-scanned. Full validation statistics above were computed over all 876 rows and all retained candidates.

## Follow-up: error diagnosis

Static tracing of the six `KeyError: 'H'` rows found two fragment-event checks that incremented `counts['H']` directly even when a candidate fragment formula contained no hydrogen key. The code now applies hydrogen deltas through a `Counter`, which treats a missing element count as zero. A focused import-and-assert check for both +H and -H adjustments passes. `pytest` is not installed in `dexinliu_MSDiffusion`, so the new pytest test file could not be run with pytest in this environment. Existing annotation outputs were not regenerated, and the running Stage B training reads the already-produced annotation file, so this fix does not change the active paired experiment.
