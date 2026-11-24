"""Check that baseline inputs and our predictions align without target leakage."""

import gzip
import json
from pathlib import Path

import pytest

from src.compare_baselines_nist20 import (
    MIST_METHODS, convert_ours, prepare_inputs, run_other, train_mist, train_msanchor,
    verify_mist_training_subset,
)


def _gzip_json(path: Path, value) -> None:
    with gzip.open(path, "wt", encoding="utf-8") as output:
        json.dump(value, output)


def test_same_subset_conversion(tmp_path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    source_rows = [
        {"inchikey": "KEY-A", "formula": "C2H6O", "peaks": [[31, 100]], "id": 11},
        {"inchikey": "KEY-B", "formula": "CH4", "peaks": [[15, 50]], "id": 12},
    ]
    with gzip.open(data_dir / "test_inputs.jsonl.gz", "wt", encoding="utf-8") as output:
        for row in source_rows:
            output.write(json.dumps(row) + "\n")
    _gzip_json(data_dir / "test_references.json.gz", {
        "structures": {"KEY-A": "CCO", "KEY-B": {"smiles": "C"}}
    })
    comparison = tmp_path / "comparison"
    inputs = prepare_inputs(data_dir, comparison)
    assert prepare_inputs(data_dir, comparison) == inputs
    assert len(inputs) == 2
    assert all("inchikey" not in row and "smiles" not in row for row in inputs)
    truth = [json.loads(line) for line in (comparison / "ground_truth.jsonl").read_text().splitlines()]
    assert [row["sample_id"] for row in inputs] == [row["sample_id"] for row in truth]

    ours = tmp_path / "test_samples.json"
    ours.write_text(json.dumps({
        "metrics": {"samples_per_input": 2},
        "results": [
            {"input_index": 0, "candidate_index": 0, "smiles": "CCO", "raw_smiles": "CCO", "reference": "CCO", "formula": "C2H6O"},
            {"input_index": 0, "candidate_index": 1, "smiles": None, "raw_smiles": "CC", "reference": "CCO", "formula": "C2H6O"},
            {"input_index": 1, "candidate_index": 0, "smiles": "C", "raw_smiles": "C", "reference": "C", "formula": "CH4"},
            {"input_index": 1, "candidate_index": 1, "smiles": None, "raw_smiles": None, "reference": "C", "formula": "CH4"},
        ],
    }), encoding="utf-8")
    progress = Path(str(ours) + ".progress.jsonl")
    progress.write_text(
        json.dumps({"input_index": 0, "sample_inference_seconds": 1.2}) + "\n" +
        json.dumps({"input_index": 1, "sample_inference_seconds": 2.3}) + "\n",
        encoding="utf-8",
    )
    converted = convert_ours(inputs, ours, comparison, 2)
    prediction = [json.loads(line) for line in converted.read_text(encoding="utf-8").splitlines()]
    assert prediction[0]["candidates"] == [{"smiles": "CCO"}, None]
    assert prediction[1]["inference_seconds"] == 2.3
    assert [row["sample_id"] for row in prediction] == [row["sample_id"] for row in truth]

    swapped = json.loads(ours.read_text(encoding="utf-8"))
    swapped["results"][0]["reference"] = "C"
    ours.write_text(json.dumps(swapped), encoding="utf-8")
    with pytest.raises(ValueError, match="参考结构或分子式"):
        convert_ours(inputs, ours, comparison, 2)


def test_reject_different_test_subset(tmp_path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    with gzip.open(data_dir / "test_inputs.jsonl.gz", "wt", encoding="utf-8") as output:
        output.write(json.dumps({"inchikey": "KEY-A", "formula": "C", "peaks": [[1, 2]]}) + "\n")
    _gzip_json(data_dir / "test_references.json.gz", {"structures": {"KEY-A": "C"}})
    comparison = tmp_path / "comparison"
    prepare_inputs(data_dir, comparison)
    _gzip_json(data_dir / "test_references.json.gz", {"structures": {"KEY-A": "N"}})
    with pytest.raises(ValueError, match="另一组数据"):
        prepare_inputs(data_dir, comparison)


def test_validation_first_n_uses_its_own_references_and_manifest(tmp_path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    with gzip.open(data_dir / "validation_inputs.jsonl.gz", "wt", encoding="utf-8") as output:
        for key in ("KEY-A", "KEY-B"):
            output.write(json.dumps({"inchikey": key, "formula": "CH4", "peaks": [[15, 1]]}) + "\n")
    _gzip_json(data_dir / "validation_references.json.gz",
               {"structures": {"KEY-A": "C", "KEY-B": "C"}})
    comparison = tmp_path / "validation_comparison"
    rows = prepare_inputs(data_dir, comparison, split="validation", max_samples=1)
    assert len(rows) == 1
    truth = [json.loads(line) for line in (comparison / "ground_truth.jsonl").read_text().splitlines()]
    assert len(truth) == 1 and truth[0]["target_inchikey"] == "KEY-A"
    with pytest.raises(ValueError, match="另一组数据"):
        prepare_inputs(data_dir, comparison, split="validation", max_samples=2)


def test_baseline_training_uses_fixed_train_validation_subset(tmp_path, monkeypatch):
    import src.compare_baselines_nist20 as comparison_module

    sdf = tmp_path / "nist.sdf"
    sdf.write_text("", encoding="utf-8")
    monkeypatch.setattr(comparison_module, "NIST_SDF", sdf)
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    for split in ("train", "validation"):
        (data_dir / f"{split}.json").write_text("{}", encoding="utf-8")
    comparison_dir = tmp_path / "comparison"
    commands = []

    def fake_run(command, *, cwd, env, check):
        commands.append((command, env["CUDA_VISIBLE_DEVICES"]))
        adapter = Path(command[1]).name
        slug = next(slug for slug, filename in MIST_METHODS.values() if filename == adapter)
        checkpoint = comparison_dir / "training" / slug / "seed_42" / "best.pt"
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        checkpoint.write_bytes(b"checkpoint")

    monkeypatch.setattr(comparison_module.subprocess, "run", fake_run)
    for method in MIST_METHODS:
        assert train_mist(method, data_dir, comparison_dir, [4, 5], 42).is_file()
    verify_mist_training_subset(data_dir, comparison_dir, 42)
    with pytest.raises(ValueError, match="不匹配"):
        verify_mist_training_subset(data_dir, comparison_dir, 43)
    assert commands[0][1] == "4,5"
    assert commands[0][0][commands[0][0].index("--split-dir") + 1] == str(data_dir)
    assert commands[0][0][commands[0][0].index("--sdf") + 1] == str(sdf)
    assert "--train" in commands[0][0]
    train_mist("MIST+MSNovelist", data_dir, comparison_dir, [4, 5], 42)
    assert len(commands) == 4  # 原训练器负责判断 best.pt 是中途检查点还是已完成


def test_msanchor_uses_selected_train_validation_directory(tmp_path, monkeypatch):
    import src.compare_baselines_nist20 as comparison_module

    sdf = tmp_path / "nist.sdf"
    sdf.write_text("", encoding="utf-8")
    monkeypatch.setattr(comparison_module, "NIST_SDF", sdf)
    subset_dir = tmp_path / "subset"
    subset_dir.mkdir()
    for split in ("train", "validation"):
        (subset_dir / f"{split}.json").write_text("{}", encoding="utf-8")
    comparison = tmp_path / "comparison"
    commands = []

    def fake_run(command, *, cwd, env, check):
        commands.append(command)
        checkpoint = comparison / "training" / "msanchor" / "stage2_seed_42_best.pt"
        checkpoint.parent.mkdir(parents=True)
        checkpoint.write_bytes(b"checkpoint")

    monkeypatch.setattr(comparison_module.subprocess, "run", fake_run)
    assert train_msanchor(subset_dir, comparison, [4, 5], 42).is_file()
    command = commands[0]
    assert command[command.index("--split-dir") + 1] == str(subset_dir)
    assert command[command.index("--sdf") + 1] == str(sdf)
    assert "--stage1-split-dir" not in command


def test_other_adapter_reads_root_data_without_baseline_link(tmp_path, monkeypatch):
    import src.compare_baselines_nist20 as comparison_module

    input_path = tmp_path / "model_input.jsonl"
    input_path.write_text('{"sample_id":"A"}\n', encoding="utf-8")
    checkpoint = tmp_path / "model.pt"
    checkpoint.write_bytes(b"checkpoint")
    comparison = tmp_path / "comparison"
    comparison.mkdir()
    calls = []

    def fake_run(command, *, cwd, env, check):
        calls.append((command, env))
        output = Path(command[command.index("--output") + 1])
        output.write_text('{"sample_id":"A","candidates":[]}\n', encoding="utf-8")

    monkeypatch.setattr(comparison_module.subprocess, "run", fake_run)
    result = run_other("MBGen", [{"sample_id": "A"}], input_path,
                       comparison, tmp_path / "subset", 1, 5, 42, checkpoint)
    assert result.is_file()
    command, env = calls[0]
    assert command[command.index("--input") + 1] == str(input_path)
    assert command[command.index("--checkpoint") + 1] == str(checkpoint)
    assert "--skip-evaluation" in command
    assert env["CUDA_VISIBLE_DEVICES"] == "1"
    assert env["MSMS_DATA_ROOT"] == str(comparison_module.ROOT / "data")
