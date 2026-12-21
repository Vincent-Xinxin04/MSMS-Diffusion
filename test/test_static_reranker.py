import json
import subprocess
import sys
from pathlib import Path

from src.reranker.apply_static_reranker import DEFAULT_WEIGHTS, score_group


def test_score_group_uses_candidate_frequency_and_sampled_stability():
    ranked = [
        {
            "smiles": "CCO",
            "ranking_score": 0.5,
            "raw_fit_score": -0.2,
            "candidate_frequency": 1,
            "fragment_support_mean": 0.1,
            "fragment_support_coverage": 0.2,
            "fragment_bond_type_logp": -1.0,
            "final_step_attempts_used": 10,
            "formula_guided_edge_edits_tested": 5,
        },
        {
            "smiles": "COC",
            "ranking_score": 0.4,
            "raw_fit_score": -0.1,
            "candidate_frequency": 12,
            "fragment_support_mean": 0.8,
            "fragment_support_coverage": 0.9,
            "fragment_bond_type_logp": -0.2,
            "final_step_attempts_used": 1,
            "formula_guided_edge_edits_tested": 0,
        },
        {"smiles": None, "ranking_score": None},
    ]
    sampled = [
        {"accepted_smiles": "CCO", "raw_fit_score": -0.9},
        {"accepted_smiles": "CCO", "raw_fit_score": -0.1},
        {"accepted_smiles": "COC", "raw_fit_score": -0.1},
        {"accepted_smiles": "COC", "raw_fit_score": -0.1},
    ]

    for feat in (
        "frequency",
        "fragment_mean",
        "fragment_coverage",
        "fragment_bond_logp",
        "fit_stability",
        "neg_attempts",
        "neg_edits",
    ):
        w = {**DEFAULT_WEIGHTS, "base": 0.0, feat: 1.0}
        scores = score_group(ranked, w, sampled_candidates=sampled)
        assert scores[1] > scores[0], f"Feature {feat} failed to rank better candidate higher: {scores}"


def test_cli_reads_rich_fields_from_progress_when_results_omits_them(tmp_path: Path):
    source_json = tmp_path / "source.json"
    progress_jsonl = Path(str(source_json) + ".progress.jsonl")
    weights_json = tmp_path / "weights.json"
    out_json = tmp_path / "reranked.json"

    # Compact results rows intentionally omit fragment/frequency fields (matching src/sample.py)
    source_payload = {
        "metrics": {"samples_per_input": 3},
        "results": [
            {"id": 0, "input_index": 0, "candidate_index": 0, "smiles": "CCO", "ranking_score": 0.9},
            {"id": 1, "input_index": 0, "candidate_index": 1, "smiles": "COC", "ranking_score": 0.1},
            {"id": 2, "input_index": 0, "candidate_index": 2, "smiles": None, "ranking_score": None},
        ],
    }
    progress_row = {
        "input_index": 0,
        "ranked_candidates": [
            {"smiles": "CCO", "ranking_score": 0.9, "candidate_frequency": 1, "fragment_support_coverage": 0.1},
            {"smiles": "COC", "ranking_score": 0.1, "candidate_frequency": 9, "fragment_support_coverage": 0.95},
            {"smiles": None, "ranking_score": None},
        ],
        "sampled_candidates": [],
    }
    source_json.write_text(json.dumps(source_payload), encoding="utf-8")
    progress_jsonl.write_text(json.dumps(progress_row) + "\n", encoding="utf-8")
    weights_json.write_text(
        json.dumps({"base": 0.0, "frequency": 0.5, "fragment_coverage": 0.5}),
        encoding="utf-8",
    )

    subprocess.run(
        [
            sys.executable,
            "-m",
            "src.reranker.apply_static_reranker",
            "--source-output",
            str(source_json),
            "--weights",
            str(weights_json),
            "--output",
            str(out_json),
        ],
        check=True,
    )
    reranked = json.loads(out_json.read_text(encoding="utf-8"))
    smiles_order = [row["smiles"] for row in reranked["results"]]
    assert smiles_order == ["COC", "CCO", None]
