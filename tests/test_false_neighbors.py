import numpy as np
import pytest
from scipy.spatial.distance import cdist
from scipy.sparse import csr_matrix
from sklearn.metrics.pairwise import haversine_distances

from imste import FalseNeighborResult, false_neighbor_rate


def test_identity_and_fold_with_independent_thresholds():
    x = np.array([0., 1., 100., 101.])[:, None]
    folded = np.array([0., 100., 1., 101.])[:, None]
    assert false_neighbor_rate(x, x, n_neighbors=1).rate == 0
    result = false_neighbor_rate(x, folded, n_neighbors=1, sample_indices=[2, 0])
    assert isinstance(result, FalseNeighborResult) and result.rate == 1
    np.testing.assert_array_equal(result.anchor_indices, [0, 2])
    np.testing.assert_array_equal(result.embedding_neighbors[:, 0], [2, 0])
    np.testing.assert_array_equal(result.source_radii, [1., 1.])
    np.testing.assert_array_equal(result.per_point_counts, [1, 1])
    np.testing.assert_array_equal(result.per_point_rate, [1., 1.])
    assert not result.false_mask.flags.writeable
    assert false_neighbor_rate(x, folded, n_neighbors=1, min_source_distance=100).rate == 0
    assert false_neighbor_rate(x, folded, n_neighbors=1, n_reference_neighbors=2).rate == 0
    assert false_neighbor_rate(x, folded, n_neighbors=1, radius_multiplier=100).rate == 0


def test_haversine_and_precomputed_agree_on_fold():
    x = np.deg2rad([[0, 0], [0, 1], [0, 90], [0, 91]])
    y = np.array([0., 100., 1., 101.])[:, None]
    kw = dict(n_neighbors=1, min_source_distance=1000 / 6371.0088)
    a = false_neighbor_rate(x, y, metric="haversine", **kw)
    b = false_neighbor_rate(haversine_distances(x), cdist(y, y), metric="precomputed",
                            embedding_metric="precomputed", **kw)
    np.testing.assert_allclose(a.source_distances, b.source_distances)
    np.testing.assert_allclose(a.source_radii, b.source_radii)
    assert a.rate == b.rate == 1


@pytest.mark.parametrize("metric", ["euclidean", "cosine", "manhattan"])
def test_sparse_and_dense_agree(metric):
    r = np.random.default_rng(10)
    x = r.normal(size=(35, 4))
    y = r.normal(size=(35, 2))
    a = false_neighbor_rate(x, y, n_neighbors=3, metric=metric, radius_multiplier=1.5)
    b = false_neighbor_rate(csr_matrix(x), y, n_neighbors=3, metric=metric, radius_multiplier=1.5)
    np.testing.assert_allclose(a.source_distances, b.source_distances)
    np.testing.assert_array_equal(a.false_mask, b.false_mask)


def test_callable_with_params_matches_dense_distances():
    rng = np.random.default_rng(8)
    x, y = rng.random((20, 3)), rng.random((20, 2))
    def distance(a, b, w):
        return float(np.abs(a - b) @ w)
    w = np.array([2, 3, 4])
    a = false_neighbor_rate(x, y, n_neighbors=2, metric=distance, metric_params={"w": w})
    b = false_neighbor_rate(cdist(x, x, metric=distance, w=w), y, n_neighbors=2, metric="precomputed")
    np.testing.assert_allclose(a.source_distances, b.source_distances)
    np.testing.assert_array_equal(a.false_mask, b.false_mask)


def test_duplicate_points_remain_eligible_without_self_links():
    x = np.zeros((12, 3))
    a = false_neighbor_rate(x, x, n_neighbors=2, sample_indices=[10, 5])
    assert a.rate == 0 and np.all(a.embedding_neighbors != a.anchor_indices[:, None])
    np.testing.assert_array_equal(a.source_radii, [0, 0])


@pytest.mark.parametrize("kwargs,match", [
    ({"radius_multiplier": np.nan}, "radius_multiplier"),
    ({"min_source_distance": -1}, "min_source_distance"),
    ({"n_neighbors": False}, "n_neighbors"),
    ({"n_reference_neighbors": 11}, "n_reference_neighbors"),
    ({"sample_indices": [0, 0]}, "duplicate"),
    ({"metric": "seuclidean"}, "metric_params"),
])
def test_validation(kwargs, match):
    x = np.arange(11.)[:, None]
    with pytest.raises(ValueError, match=match):
        false_neighbor_rate(x, x, **kwargs)
