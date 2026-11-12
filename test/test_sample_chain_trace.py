"""Reverse-chain snapshots distinguish connectivity from excess valence."""

import numpy as np
import pytest

pytest.importorskip("rdkit")

from src.sample import _chain_graph_stats


def test_chain_stats_count_bonds_components_and_overvalence():
    edges = np.zeros((1, 4, 4), dtype=np.int64)
    for other in (1, 2, 3):
        edges[0, 0, other] = 1
        edges[0, other, 0] = 1
    stats = _chain_graph_stats(
        edges, np.zeros((1, 4), dtype=np.int64), [4],
        np.array([0, 1, 2, 3, 1.5]), np.array([2]),
    )
    assert stats == {
        "sampled_bonds": 3.0,
        "overvalent_atoms": 1.0,
        "components": 1.0,
    }
