"""Caching deterministic spectrum preparation must retain all training views."""
import json
from collections import defaultdict
from unittest.mock import patch

from src.datasets.spectra_dataset import RawSpectrumSplit, iter_spectrum_batches


def test_prepared_cache_reuses_groups_without_losing_spectra(tmp_path):
    records = {}
    for key in ("AAAA-BBBB-CCCC", "DDDD-EEEE-FFFF"):
        records[key] = {
            "inchikey": key,
            "formula": "C2H6O",
            "spectra": [
                {"spectrum_type": "MS2", "peaks": [[31.0, 100.0], [45.0, 25.0]],
                 "precursor_type": "[M+H]+", "instrument_type": "HCD", "ion_mode": "P",
                 "collision_energy": str(energy)}
                for energy in (20, 30, 40)
            ],
        }
    path = tmp_path / "train.json"
    path.write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")

    def collect(split, epoch, cache):
        return [(key, first["energy_text"], second["energy_text"], duplicate)
                for batch in iter_spectrum_batches(
                    split, epoch=epoch, seed=42, molecules_per_batch=2,
                    max_peaks=4, cache_prepared=cache,
                ) for key, first, second, duplicate in batch]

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
