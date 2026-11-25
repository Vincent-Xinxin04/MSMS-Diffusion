import json

import pytest

from data_processing import build_annotation_complement as complement
from src.experiment_subset_nist20 import write_grouped


def _write_split(path, molecules):
    assert write_grouped(path, molecules.items()) == len(molecules)


def _iter_groups(path):
    yield from json.loads(path.read_text(encoding="utf-8")).items()


def test_complement_reuses_exact_spectrum_ids_and_keeps_unmatched_spectra(tmp_path, monkeypatch):
    monkeypatch.setattr(complement, "iter_groups", _iter_groups)
    full = tmp_path / "full"
    excluded = tmp_path / "excluded"
    output = tmp_path / "complement"
    full.mkdir()
    excluded.mkdir()

    _write_split(full / "train.json", {
        "MOL-A": {"formula": "C2H4", "spectra": [
            {"id": "a1"}, {"id": "a2"},
        ]},
        "MOL-B": {"formula": "CH4", "spectra": [{"id": "b1"}]},
    })
    _write_split(excluded / "train.json", {
        "MOL-A": {"formula": "C2H4", "spectra": [{"id": "a1"}]},
    })
    _write_split(full / "validation.json", {
        "MOL-V": {"formula": "H2O", "spectra": [{"id": "v1"}]},
    })
    _write_split(excluded / "validation.json", {
        "MOL-V": {"formula": "H2O", "spectra": [{"id": "v1"}]},
    })

    manifest = complement.build(full, excluded, output)

    train = json.loads((output / "train.json").read_text(encoding="utf-8"))
    assert set(train) == {"MOL-A", "MOL-B"}
    assert [row["id"] for row in train["MOL-A"]["spectra"]] == ["a2"]
    assert manifest["counts"]["train"] == {
        "full_molecules": 2,
        "full_spectra": 3,
        "reused_molecules": 1,
        "reused_spectra": 1,
        "complement_molecules": 2,
        "complement_spectra": 2,
    }
    assert manifest["counts"]["validation"]["reused_spectra"] == 1
    assert manifest["counts"]["validation"]["complement_spectra"] == 0


def test_complement_rejects_reused_spectrum_missing_from_full_input(tmp_path, monkeypatch):
    monkeypatch.setattr(complement, "iter_groups", _iter_groups)
    full = tmp_path / "full"
    excluded = tmp_path / "excluded"
    full.mkdir()
    excluded.mkdir()
    for split in ("train", "validation"):
        _write_split(full / f"{split}.json", {
            "MOL-A": {"spectra": [{"id": f"{split}-present"}]},
        })
        _write_split(excluded / f"{split}.json", {
            "MOL-A": {"spectra": [{"id": f"{split}-missing"}]},
        })

    with pytest.raises(ValueError, match="Reused spectrum is absent"):
        complement.build(full, excluded, tmp_path / "complement")
