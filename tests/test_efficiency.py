"""Parity checks for alternative storage and execution paths."""

import numpy as np
import pytest
from scipy.sparse import coo_matrix

from imste import _optimizer as opt
from imste.mst import prim
from imste.mst.graph import iterated_graph_edges


@pytest.mark.parametrize("metric", ["euclidean", "cosine"])
def test_prim_streaming_matches_retained_distances(monkeypatch, metric):
    X = np.array([[0, 0], [1, 1], [1, 1], [-1, 0], [0, 1]], dtype=float)
    expected = prim.iterated_prim_edges(X, 7, metric=metric, return_ranks=True)
    monkeypatch.setattr(prim, "_PRIM_DISTANCE_BYTES", 0)
    original = prim.cdist

    def check_row(row, matrix, **kwargs):
        assert len(row) == 1
        return original(row, matrix, **kwargs)

    monkeypatch.setattr(prim, "cdist", check_row)
    actual = prim.iterated_prim_edges(X, 7, metric=metric, return_ranks=True)
    for a, b in zip(actual, expected):
        np.testing.assert_array_equal(a, b)


def test_graph_ties_duplicate_minimum_zero_and_reuse():
    graph = coo_matrix(
        ([9, 4, 0, 1, 1, 0], ([0, 0, 1, 2, 1, 3], [1, 1, 0, 0, 2, 4])),
        shape=(6, 6),
    )
    progress = []
    edges, ranks = iterated_graph_edges(
        graph, 2, lambda i, n, detail: progress.append((i, n)), return_ranks=True
    )
    np.testing.assert_array_equal(
        edges, [[0, 1], [3, 4], [0, 2], [1, 2], [0, 1], [3, 4]]
    )
    np.testing.assert_array_equal(ranks, [1, 1, 1, 2, 2, 2])
    assert progress == [(1, 2), (2, 2)]


def test_unique_neighbors_and_reused_negative_buffer(monkeypatch):
    # Node 0 has three incident edges but only two distinct neighbors.
    edges = np.array([[0, 1], [1, 0], [0, 2], [1, 2], [1, 3]])
    storage = np.full((6, 2, 10), 99, dtype=np.int32)
    snapshots = []
    for budget in (1024, 0):
        monkeypatch.setattr(opt, "_BITSET_BYTES", budget)
        degree, offsets, neighbors = opt._sampling_graph(edges, 4)
        assert neighbors.itemsize == (1 if budget else 4)
        np.testing.assert_array_equal(degree, [2, 3, 2, 1])
        storage.fill(99)
        count = opt._sample_epoch_negatives(
            np.arange(5, dtype=np.int32),
            edges,
            degree,
            offsets,
            neighbors,
            4,
            storage,
            9,
        )
        assert count == 60
        assert np.all(storage[0, 0] == 3)
        assert np.all(storage[0, 1] == -1)
        assert np.all(storage[5] == 99)
        snapshots.append(storage.copy())
    np.testing.assert_array_equal(*snapshots)


def test_zero_repulsion_skips_sampling_graph(monkeypatch):
    def unexpected(*args):
        pytest.fail("constructed sampling graph without repulsion")

    monkeypatch.setattr(opt, "_sampling_graph", unexpected)
    embedding = np.eye(3, dtype=np.float32)
    opt.optimize_embedding(
        embedding,
        np.array([[0, 1], [1, 2]]),
        np.array([1, 2]),
        n_epochs=4,
        learning_rate=0.01,
        negative_ratio=5,
        lambda_rep=0.0,
        epsilon=1e-4,
        margin=1.0,
        temperature=0.5,
        random_state=42,
    )
    assert np.isfinite(embedding).all()
    assert not np.array_equal(embedding, np.eye(3))
