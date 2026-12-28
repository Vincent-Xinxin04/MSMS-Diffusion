"""Data pipeline tests: annotation formula adjustment, complement split, and spectrum cache."""
import json
from collections import defaultdict
from unittest.mock import patch

import pytest

from data_processing import build_annotation_complement as complement
from data_processing.annotate_icicle_msms import _adjust_formula_counts
from src.datasets.spectra_dataset import RawSpectrumSplit, iter_spectrum_batches
from data_processing.subset_nist20 import write_grouped


def test_hydrogen_delta_adds_hydrogen_when_fragment_formula_has_none():
    assert dict(_adjust_formula_counts({"C": 2}, "H", 1)) == {"C": 2, "H": 1}


def test_hydrogen_delta_can_remove_hydrogen_from_fragment_formula():
    assert dict(_adjust_formula_counts({"C": 2}, "H", -1)) == {"C": 2, "H": -1}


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
        "MOL-A": {"formula": "C2H4", "spectra": [{"id": "a1"}, {"id": "a2"}]},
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
        _write_split(full / f"{split}.json", {"MOL-A": {"spectra": [{"id": f"{split}-present"}]}})
        _write_split(excluded / f"{split}.json", {"MOL-A": {"spectra": [{"id": f"{split}-missing"}]}})

    with pytest.raises(ValueError, match="Reused spectrum is absent"):
        complement.build(full, excluded, tmp_path / "complement")


def test_prepared_cache_reuses_groups_without_losing_spectra(tmp_path):
    records = {}
    for key in ("AAAA-BBBB-CCCC", "DDDD-EEEE-FFFF"):
        records[key] = {
            "inchikey": key,
            "formula": "C2H6O",
            "spectra": [
                {
                    "spectrum_type": "MS2",
                    "peaks": [[31.0, 100.0], [45.0, 25.0]],
                    "precursor_type": "[M+H]+",
                    "instrument_type": "HCD",
                    "ion_mode": "P",
                    "collision_energy": str(energy),
                }
                for energy in (20, 30, 40)
            ],
        }
    path = tmp_path / "train.json"
    path.write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")

    def collect(split, epoch, cache):
        return [
            (key, first["energy_text"], second["energy_text"], duplicate)
            for batch in iter_spectrum_batches(
                split, epoch=epoch, seed=42, molecules_per_batch=2,
                max_peaks=4, cache_prepared=cache,
            )
            for key, first, second, duplicate in batch
        ]

    with RawSpectrumSplit(path) as split:
        original = collect(split, 0, False)
        cached = collect(split, 0, True)
        assert original == cached
        assert len(split._prepared_cache) == 2
        with patch.object(RawSpectrumSplit, "__getitem__", side_effect=AssertionError("reparsed")):
            next_epoch = collect(split, 1, True)
        seen = defaultdict(set)
        for key, first, second, _ in next_epoch:
            seen[key].update((first, second))
        assert all(seen[key] == {"20", "30", "40"} for key in records)
