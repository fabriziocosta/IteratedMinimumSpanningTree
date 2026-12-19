from collections import Counter

import numpy as np
import pytest
from scipy.sparse import csr_matrix
from sklearn.base import clone

from imste import IteratedMinimumSpanningTreeEmbedder as IMSTE
from imste._cluster_bridges import _balanced_tree_labels, _edge_keys


@pytest.mark.parametrize("star", [False, True])
def test_tree_partition_respects_group_bounds(star):
    n = 103
    parent = np.r_[-1, np.zeros(n - 1, dtype=int) if star else np.arange(n - 1)]
    counts = Counter(_balanced_tree_labels(parent, 10))
    assert len(counts) == 10
    assert all(7 <= size <= 13 for size in counts.values())


def test_bridge_graph_keeps_original_edges_ranks_and_excludes_same_group():
    X = np.random.default_rng(42).normal(size=(90, 4))
    options = dict(n_msts=2, n_epochs=3, device="cpu", random_state=7,
                   mst_method="prim", density_compaction=False, neighbor_repair=False)
    base = IMSTE(**options).fit(X)
    tuned = clone(IMSTE(**options, use_n_clusters=10)).fit(X)
    assert base.bridge_clusters_ is None and base.bridge_edge_count_ == 0
    count = len(base.graph_edges_)
    np.testing.assert_array_equal(tuned.graph_edges_[:count], base.graph_edges_)
    np.testing.assert_array_equal(tuned.graph_ranks_[:count], base.graph_ranks_)
    assert tuned.bridge_edge_count_ == 2 * (len(X) - 1)
    edges = tuned.graph_edges_[count:]
    a,z = edges.T
    assert np.all(tuned.bridge_clusters_[a] != tuned.bridge_clusters_[z])
    keys = _edge_keys(edges, len(X))
    assert len(np.unique(keys)) == len(keys)
    assert not np.intersect1d(keys, _edge_keys(base.graph_edges_, len(X))).size
    np.testing.assert_array_equal(
        tuned.graph_ranks_[count:], np.repeat(base.graph_ranks_.max() + np.arange(1,3), len(X)-1))
    assert np.isfinite(tuned.embedding_).all()


def test_cluster_bridge_validation():
    X = np.random.default_rng(0).normal(size=(10, 3))
    for invalid in (True, 1, 2.5, 11):
        with pytest.raises(ValueError, match="use_n_clusters"):
            IMSTE(use_n_clusters=invalid, device="cpu").fit(X)
    with pytest.raises(ValueError, match="dense Euclidean"):
        IMSTE(use_n_clusters=2, device="cpu").fit(csr_matrix(X))
    with pytest.raises(ValueError, match="not fit_graph"):
        IMSTE(use_n_clusters=2, device="cpu").fit_graph(csr_matrix(np.eye(10)))


def test_explorer_nullable_cluster_count():
    from fastapi import HTTPException
    from webapp.backend.app.main import _fit_estimator_options, estimator_parameters
    assert _fit_estimator_options({})["use_n_clusters"] is None
    assert _fit_estimator_options({"use_n_clusters": None})["use_n_clusters"] is None
    assert _fit_estimator_options({"use_n_clusters": 10})["use_n_clusters"] == 10
    assert next(row for row in estimator_parameters() if row["name"] == "use_n_clusters")["default"] is None
    with pytest.raises(HTTPException, match="whole number"):
        _fit_estimator_options({"use_n_clusters": True})
