import numpy as np
import pytest

from notebooks.anchormap_benchmark import benchmark_common as bench


def test_perfect_local_preservation():
    X = np.random.default_rng(9).normal(size=(90, 2))
    ref = bench.local_reference(X, k=5, queries=30, rank_points=50)
    stats = bench.local_scores(X, X, ref, k=5)
    assert stats == pytest.approx({
        "recall": 1, "lcmc": 1 - 5/89, "trustworthiness": 1, "continuity": 1,
    })


def test_neighbors_exclude_query_rows_even_when_coordinates_tie():
    X = np.repeat(np.arange(8, dtype=float), 4).reshape(-1, 1)
    rows = np.array([1, 6, 12, 19])
    result = bench.neighbors(X, rows, 2)
    assert result.shape == (4, 2)
    assert not (result == rows[:, None]).any()


def test_global_reference_is_reproducible_and_correlation_ignores_scale():
    X = np.random.default_rng(2).normal(size=(60, 2))
    ref = bench.global_reference(X, rank_points=40, pairs=200, sources=8)
    high = bench.global_scores(X, ref)
    assert high["distance_spearman"] == pytest.approx(1)
    assert high["reachable_fraction"] == 1
    assert bench.global_scores(3 * X + 12, ref) == pytest.approx(high)
    assert bench.global_scores(X, bench.global_reference(X, 40, 200, 8)) == pytest.approx(high)


def test_unlabelled_manifold_is_not_a_class_dataset():
    X, labels = bench.load_dataset("swissroll", max_points=50)
    assert labels is None and X.shape == (50, 3)
    assert bench.class_scores(X, X[:, :2], labels) == {}
