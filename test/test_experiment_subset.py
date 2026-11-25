"""Checks for deterministic molecule sampling and encoder-compatible output."""
import json
import gzip
import subprocess
import sys
import types

import pytest

from src import experiment_nist20 as experiment
from src import experiment_subset_nist20 as subset
from src.experiment_subset_nist20 import select_molecules, select_spectra, write_grouped
from src.experiment_nist20 import gpu_ids, check_training_settings, seed_extended_baseline


def test_failed_experiment_stage_stops_its_workers(monkeypatch):
    class FailedStage:
        pid = 12345

        def wait(self):
            return 7

    created = []
    stopped = []
    monkeypatch.setattr(experiment.subprocess, "Popen", lambda *args, **kwargs: (
        created.append((args, kwargs)) or FailedStage()
    ))
    monkeypatch.setattr(experiment, "_stop_stage", lambda process: stopped.append(process.pid))

    with pytest.raises(subprocess.CalledProcessError) as error:
        experiment.run(["python", "-m", "src.train"], {})

    assert error.value.returncode == 7
    assert stopped == [12345]
    assert created[0][1]["start_new_session" if experiment.os.name == "posix" else "creationflags"]


def test_interrupted_experiment_stage_stops_its_workers(monkeypatch):
    class InterruptedStage:
        pid = 24680

        def wait(self):
            raise KeyboardInterrupt

    stopped = []
    monkeypatch.setattr(experiment.subprocess, "Popen", lambda *args, **kwargs: InterruptedStage())
    monkeypatch.setattr(experiment, "_stop_stage", lambda process: stopped.append(process.pid))

    with pytest.raises(KeyboardInterrupt):
        experiment.run(["python", "-m", "src.train"], {})
    assert stopped == [24680]


def test_posix_stage_cleanup_signals_the_whole_group(monkeypatch):
    signals = []
    waits = []
    monkeypatch.setattr(experiment, "os", types.SimpleNamespace(
        name="posix", killpg=lambda pgid, signum: signals.append((pgid, signum))
    ))
    monkeypatch.setattr(experiment, "signal", types.SimpleNamespace(SIGTERM=15, SIGKILL=9))

    class Stage:
        pid = 67890

        def wait(self, timeout=None):
            waits.append(timeout)

    experiment._stop_stage(Stage())
    assert signals == [(67890, 15), (67890, 9)]
    assert waits == [5, None]


def test_stratified_selection_is_exact_and_stable():
    groups = [(f"key-{index}", "small|P|one" if index < 10 else "large|N|many")
              for index in range(30)]
    first = select_molecules(groups, 1 / 3, 42)
    assert len(first) == 10
    assert first == select_molecules(groups, 1 / 3, 42)
    assert first != select_molecules(groups, 1 / 3, 43)
    assert 2 <= sum(key in first for key, label in groups if label == "small|P|one") <= 4


def test_cross_split_connectivity_is_excluded_before_sampling():
    groups = {
        "train": [("AAA-STEREO1", "x"), ("BBB-STEREO1", "x")],
        "validation": [("AAA-STEREO2", "x"), ("CCC-STEREO1", "x")],
        "test": [("BBB-STEREO2", "x"), ("CCC-STEREO2", "x"), ("DDD-STEREO1", "x")],
    }
    cleaned, excluded = subset.remove_cross_split_connectivity(groups)
    assert [key for key, _ in cleaned["train"]] == ["AAA-STEREO1", "BBB-STEREO1"]
    assert [key for key, _ in cleaned["validation"]] == ["CCC-STEREO1"]
    assert [key for key, _ in cleaned["test"]] == ["DDD-STEREO1"]
    assert excluded == {"train": [], "validation": ["AAA-STEREO2"],
                        "test": ["BBB-STEREO2", "CCC-STEREO2"]}


def test_spectrum_selection_prefers_different_conditions():
    rows = [{"id": str(index), "collision_energy": energy, "peaks": [[100, 1]]}
            for index, energy in enumerate(("10", "10", "20", "30"))]
    chosen = select_spectra("molecule", rows, 3, 42)
    assert len(chosen) == 3
    assert {row["collision_energy"] for row in chosen} == {"10", "20", "30"}


def test_grouped_json_keeps_encoder_index_layout(tmp_path):
    path = tmp_path / "train.json"
    molecule = {"inchikey": "ABC", "formula": "C2H4", "spectra": [{"id": "1", "peaks": [[10, 1]]}]}
    assert write_grouped(path, [("ABC", molecule)]) == 1
    assert json.loads(path.read_text(encoding="utf-8"))["ABC"] == molecule
    from src.datasets.spectra_dataset import RawSpectrumSplit
    with RawSpectrumSplit(path) as split:
        assert len(split) == 1
        assert split[0]["formula"] == "C2H4"


def test_prepare_matches_raw_and_annotation_spectra(monkeypatch, tmp_path):
    split_dir = tmp_path / "split"
    annotation_dir = tmp_path / "annotations"
    (split_dir / "references").mkdir(parents=True)
    annotation_dir.mkdir()
    for split in ("train", "validation", "test"):
        groups = {
            f"{split}-key-{index}": {
                "inchikey": f"{split}-key-{index}", "formula": "C2H4",
                "spectra": ([{"id": str(index), "peaks": [[100.0, 1.0]],
                              "collision_energy": "10", "spectrum_type": "MS2"},
                             {"id": f"{index}-second", "peaks": [[101.0, 1.0]],
                              "collision_energy": "20", "spectrum_type": "MS2"}]
                            if split == "validation" else
                            [{"id": str(index), "peaks": [[100.0, 1.0]],
                              "collision_energy": "10", "spectrum_type": "MS2"}]),
            } for index in range(6 if split == "validation" else 3)
        }
        (split_dir / f"{split}.json").write_text(json.dumps(groups), encoding="utf-8")
        with gzip.open(split_dir / "references" / f"{split}_references.json.gz", "wt", encoding="utf-8") as stream:
            json.dump({"structures": {key: {"smiles": "C=C", "formula": "C2H4"} for key in groups}}, stream)
        if split != "test":
            with gzip.open(annotation_dir / f"{split}_annotation.json.gz", "wt", encoding="utf-8") as stream:
                json.dump({key: {**molecule, "spectra": [
                    {**spectrum, "inchikey": key, "annotation": {"status": "ok"}}
                    for spectrum in molecule["spectra"]
                ]} for key, molecule in groups.items()}, stream)

    monkeypatch.setattr(subset, "SPLIT_DIR", split_dir)
    monkeypatch.setattr(subset, "ANNOTATION_DIR", annotation_dir)
    monkeypatch.setattr(subset, "iter_groups", lambda path: iter(json.loads(path.read_text(encoding="utf-8")).items()))
    fake_dataset = types.ModuleType("src.datasets.fegdif_dataset")
    def rows(path, retain_unannotated):
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            groups = json.load(stream)
        for key, molecule in groups.items():
            for spectrum in molecule["spectra"]:
                yield {"status": "ok", "original_record": spectrum}
    fake_dataset._iter_expanded_annotation_rows = rows
    monkeypatch.setitem(sys.modules, "src.datasets.fegdif_dataset", fake_dataset)

    output = tmp_path / "experiment" / "data"
    manifest = subset.prepare(output, 1 / 3, 42, 4)
    assert [manifest["counts"][split]["selected_molecules"]
            for split in ("train", "validation", "test")] == [1, 2, 1]
    assert manifest["counts"]["train"]["annotation_spectra"] == 1
    assert manifest["counts"]["validation"]["annotation_spectra"] == 2
    assert manifest["counts"]["train"]["annotation_status_counts"] == {"ok": 1}
    assert manifest["counts"]["validation"]["annotation_status_counts"] == {"ok": 2}
    paired = json.loads(subset.prepared_file(output, "encoder_validation.json").read_text(encoding="utf-8"))
    assert len(next(iter(paired.values()))["spectra"]) == 2
    assert subset.prepare(output, 1 / 3, 42, 4) == manifest


def test_selected_gpu_indices_and_resume_settings(tmp_path):
    assert gpu_ids(["2", "3", "4", "5"]) == [2, 3, 4, 5]
    assert gpu_ids(["2-5"]) == [2, 3, 4, 5]
    assert gpu_ids(["1,3,6"]) == [1, 3, 6]
    import pytest
    with pytest.raises(ValueError, match="不重复"):
        gpu_ids(["2", "2"])
    new_run = tmp_path / "new_run" / "nested"
    check_training_settings(new_run, {"gpu_count": 4, "batch_size_per_gpu": 16})
    assert (new_run / "training_settings.json").is_file()
    check_training_settings(new_run, {"gpu_count": 4, "batch_size_per_gpu": 16})
    with pytest.raises(ValueError, match="新的 --run-dir"):
        check_training_settings(new_run, {"gpu_count": 5, "batch_size_per_gpu": 16})


def test_extended_baseline_starts_from_exact_completed_base_checkpoint(tmp_path):
    base_dir = tmp_path / "global_only"
    base_dir.mkdir()
    base = base_dir / "latest.pt"
    base.write_bytes(b"model-and-optimizer-state")
    stage = tmp_path / "global_only_extended"
    import pytest
    with pytest.raises(FileNotFoundError, match="已完成基础模型"):
        seed_extended_baseline(base, stage)
    (base_dir / "eval_metrics.json").write_text("{}", encoding="utf-8")
    seed_extended_baseline(base, stage)
    assert (stage / "latest.pt").read_bytes() == base.read_bytes()
    assert json.loads((stage / "initial_base_checkpoint.json").read_text(encoding="utf-8"))["path"] == str(base.resolve())
    (stage / "latest.pt").write_bytes(b"continued-state")
    seed_extended_baseline(base, stage)
    assert (stage / "latest.pt").read_bytes() == b"continued-state"
