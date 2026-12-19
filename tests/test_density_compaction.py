from unittest.mock import patch

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from imste import IteratedMinimumSpanningTreeEmbedder as IMSTE
from imste._density_compaction import compact_layout


def test_all_direct_edges_are_considered():
    X = np.arange(24, dtype=float).reshape(12, 2)
    xy = np.c_[np.linspace(0, 1, 12), np.zeros(12)]
    xy[0] = [20, 20]
    radii = np.array([1., 2., 9., 10., 8., 7., 2., 3., 2., 1., 2., 2.])
    edges = np.array([[3, 6], [3, 0], [2, 5], [4, 3]])
    with patch("imste._density_compaction.feature_radius", return_value=radii):
        out, considered, moved = compact_layout(
            X, xy, edges, k=10, metric="euclidean", random_state=1
        )
    assert (considered, moved) == (12, 2)
    np.testing.assert_allclose(np.linalg.norm(out[3] - xy[0]),
                               np.linalg.norm(xy[-1] - xy[0]))
    np.testing.assert_allclose(out[2], xy[4])
    np.testing.assert_array_equal(out[[0, 4, 5, 6]], xy[[0, 4, 5, 6]])


def test_disabled_skips_density_search_and_refit_resets_counts():
    X = np.random.default_rng(8).normal(size=(60, 4))
    opts = dict(n_msts=2, n_epochs=2, device="cpu", random_state=11)
    model = IMSTE(**opts, density_compaction=True).fit(X)
    assert model.density_compaction_candidates_ == 60
    with patch("imste._density_compaction.feature_radius", side_effect=AssertionError("disabled")):
        model.set_params(density_compaction=False).fit(X)
        control = IMSTE(**opts, density_compaction=False).fit(X)
    assert model.density_compaction_moved_ == 0
    assert model.density_compaction_time_ == 0
    np.testing.assert_array_equal(model.embedding_, control.embedding_)


def test_sparse_graph_skips_compaction_without_reference_features():
    X = np.random.default_rng(8).normal(size=(24, 4))
    distances = np.linalg.norm(X[:, None] - X[None, :], axis=2)
    graph = csr_matrix(distances)
    opts = dict(n_msts=2, n_epochs=2, random_state=11, device="cpu")
    IMSTE(**opts).fit_graph(graph)
    model = IMSTE(**opts, density_compaction=True)
    model.fit_graph(graph)
    assert model.density_compaction_time_ == 0
    model.fit_graph(graph, init_features=X)
    assert model.density_compaction_candidates_ == 24
    assert model.fit_graph_transform(graph, X=X).shape == (24, 2)
    assert model.density_compaction_candidates_ == 24


@pytest.mark.parametrize("params", [
    {"density_compaction": .9}, {"density_compaction": 0}, {"density_compaction": 1.1},
    {"density_compaction_neighbors": 0}, {"density_compaction_neighbors": 2.5},
    {"density_compaction_neighbors": True},
    {"density_compaction": .9, "n_components": 3},
])
def test_invalid_settings(params):
    with pytest.raises(ValueError):
        IMSTE(**params).fit(np.arange(36.).reshape(12, 3))


def test_explorer_uses_boolean_compaction_and_migrates_legacy_refits():
    from webapp.backend.app.main import _fit_estimator_options, estimator_parameters

    fields = {row["name"]: row for row in estimator_parameters()}
    assert fields["density_compaction"]["kind"] == "bool"
    assert fields["density_compaction"]["default"] is True
    assert fields["density_compaction_neighbors"]["default"] == 10
    assert "density_compaction_sparse_fraction" not in fields
    assert "density_compaction_sparse_fraction" not in _fit_estimator_options(
        {"density_compaction_sparse_fraction": .99}
    )
    assert _fit_estimator_options({"density_compaction": None})["density_compaction"] is False
    assert _fit_estimator_options({"density_compaction": .99})["density_compaction"] is True
    assert _fit_estimator_options({"density_compaction": False})["density_compaction"] is False


def test_default_compaction_matches_explicit_settings_and_skips_other_dimensions():
    from sklearn.base import clone

    X = np.random.default_rng(42).normal(size=(48, 5))
    model = IMSTE(device="cpu")
    explicit = IMSTE(
        device="cpu", n_msts=5, n_epochs=999, label_strength=0.0,
        density_compaction=True,
    )
    np.testing.assert_array_equal(model.fit_transform(X), explicit.fit_transform(X))
    assert model.density_compaction_candidates_ == 48
    assert model.density_compaction_moved_ > 0
    higher = clone(model).set_params(n_components=3, n_epochs=2).fit(X)
    assert higher.embedding_.shape == (48, 3)
    assert higher.density_compaction_time_ == 0


def test_density_k_and_no_outward_move():
    from imste._density_compaction import feature_radius

    x = np.array([[0.], [1.], [3.], [6.]])
    np.testing.assert_allclose(feature_radius(x, "euclidean", 1, 1), [1, 1, 2, 3])
    np.testing.assert_allclose(feature_radius(x, "euclidean", 1, 2), [3, 2, 3, 5])
    xy = np.array([[0., 0.], [.2, 0.], [2., 0.], [3., 0.]])
    edges = np.array([[0, 1], [1, 2], [2, 3]])
    with patch("imste._density_compaction.feature_radius", return_value=np.array([1., 2., 3., 3.])) as density:
        out, count, moved = compact_layout(x, xy, edges, k=1, metric="euclidean", random_state=1)
        density.assert_called_once_with(x, "euclidean", 1, 1)
    assert (count, moved) == (4, 1)
    np.testing.assert_allclose(out[:, 0], [0, .2, .4, 3])
    assert compact_layout(x, xy, edges, k=4, metric="euclidean", random_state=1)[0] is xy


def test_duplicate_positions_are_skipped_and_targets_are_frozen():
    xy = np.array([[0., 0.], [0., 0.], [1., 0.], [5., 0.], [10., 0.]])
    radii = np.array([0., 0., 4., 1., 2.])
    edges = np.array([[0, 3], [3, 4]])
    with patch("imste._density_compaction.feature_radius", return_value=radii):
        out, count, moved = compact_layout(xy, xy, edges, k=1,
                                            metric="euclidean", random_state=1)
        stacked = np.zeros_like(xy)
        assert compact_layout(xy, stacked, edges, k=1,
                              metric="euclidean", random_state=1)[0] is stacked
    assert (count, moved) == (5, 2)
    np.testing.assert_allclose(out[:, 0], [0, 0, 1, 1, 9])
