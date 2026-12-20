import numpy as np
import pytest
from scipy.spatial import cKDTree
from imste.visualization import decrowd_embedding


def test_crowded_pair_spreads_without_moving_isolated_points():
    y = np.column_stack([np.arange(50, dtype=float), np.zeros(50)])
    y[1, 0] = y[0, 0] + 1e-4
    y[-1, 0] = 100
    before = y.copy()
    after = decrowd_embedding(y, n_neighbors=3, n_steps=10)
    assert np.array_equal(y, before)
    assert np.linalg.norm(after[0] - after[1]) > np.linalg.norm(y[0] - y[1])
    np.testing.assert_array_equal(after[-1], y[-1])
    scaffold = np.random.default_rng(2).normal(size=(80, 2))
    np.testing.assert_allclose(decrowd_embedding(scaffold), (decrowd_embedding(scaffold * 5 + 7) - 7) / 5)


def test_degenerate_and_disabled_maps_are_unchanged():
    flat = np.zeros((8, 2))
    np.testing.assert_array_equal(decrowd_embedding(flat), flat)
    xy = np.random.default_rng(1).normal(size=(30, 2))
    result = decrowd_embedding(xy, strength=0)
    assert result is not xy
    np.testing.assert_array_equal(result, xy)
    with pytest.raises(ValueError, match="same number"):
        decrowd_embedding(xy, xy[:-1])


def test_duplicates_separate_and_tether_caps_motion():
    y = np.random.default_rng(1).normal(size=(60, 2))
    y[1] = y[0]
    scale = .7 * np.median(cKDTree(y).query(y, k=17)[0][:, -1])
    features = np.random.default_rng(20).normal(size=(60, 8))
    result = decrowd_embedding(y, features, strength=.7)
    assert np.linalg.norm(result[1] - result[0]) > 0
    assert np.linalg.norm(result - y, axis=1).max() <= 1.75 * scale * .7 + 1e-10
