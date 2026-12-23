from unittest.mock import patch

import numpy as np
import pytest
from scipy.optimize import check_grad
from sklearn.base import clone

from imste import IteratedMinimumSpanningTreeEmbedder as IMSTE
from imste._coarse_false_neighbors import (
    coarse_false_neighbor_loss, coarse_false_neighbor_pairs, refine_aligned_centres,
)
from imste._hierarchy_grouping import refine_quotient_hierarchy


def test_fold_mining_gradient_and_unfolded_control():
    t = np.arange(65, dtype=float)
    line = np.column_stack((t, np.zeros_like(t)))
    fold = np.column_stack((np.minimum(t, 64 - t), .35 * (t > 32))) / 10
    folded_pairs = coarse_false_neighbor_pairs(fold, line)
    assert len(folded_pairs[0]) > 20
    assert not len(coarse_false_neighbor_pairs(line, line)[0])

    def value(v):
        return coarse_false_neighbor_loss(v.reshape(fold.shape), folded_pairs)[0]

    def grad(v):
        return coarse_false_neighbor_loss(v.reshape(fold.shape), folded_pairs)[1].ravel()

    assert check_grad(value, grad, fold.ravel()) < 1e-6
    g = np.repeat(np.arange(len(fold)), 2)
    x = np.repeat(line, 2, axis=0)
    z = np.repeat(fold, 2, axis=0)
    z[1::2, 1] += .001
    offsets = z[1::2] - z[::2]
    result = refine_aligned_centres(z, x, g, weight=.2, radius_multiplier=3.)
    assert result["false_neighbor_pairs"] > 20
    assert result["false_neighbor_after"] < result["false_neighbor_before"]
    np.testing.assert_allclose(z[1::2] - z[::2], offsets, atol=1e-12)


def test_loss_only_uses_coarse_nodes_and_can_be_disabled():
    x = np.random.default_rng(2).normal(size=(256, 4))
    options = dict(n_levels=3, n_msts=1, n_epochs=1, multilevel_reduction_ratio=4,
                   device="cpu", random_state=2, coarse_landmark_layout=False)
    estimator = IMSTE(**options)
    assert estimator.coarse_false_neighbor_weight == .10
    seen = []
    def tap(z, features, groups, **kw):
        seen.append((len(z), kw["false_neighbor_weight"]))
        return refine_quotient_hierarchy(z, features, groups, **kw)
    with patch("imste._hierarchy_grouping.refine_quotient_hierarchy", side_effect=tap):
        estimator.fit(x)
    assert [n for n, _ in seen] == [4, 16, 64]
    assert [w for _, w in seen] == [estimator.coarse_false_neighbor_weight] * 3
    seen.clear()
    with patch("imste._hierarchy_grouping.refine_quotient_hierarchy", side_effect=tap):
        clone(estimator).set_params(coarse_false_neighbor_weight=0).fit(x)
    assert [w for _, w in seen] == [0.] * 3
    with pytest.raises(ValueError, match="coarse_false_neighbor_weight"):
        clone(estimator).set_params(coarse_false_neighbor_weight=-1).fit(x)


def test_one_pass_applies_after_pca_centroid_placement():
    x = np.random.default_rng(2).normal(size=(128, 4))
    with patch("imste._coarse_false_neighbors.refine_aligned_centres", wraps=refine_aligned_centres) as refine:
        model = IMSTE(n_levels=1, n_msts=1, n_epochs=1, multilevel_reduction_ratio=8,
                      coarse_false_neighbor_weight=.1, coarse_landmark_layout=False, device="cpu", random_state=2)
        model.fit(x)
    refine.assert_called_once()
    assert max(model.hierarchy_grouping_levels_[0]["nodes"], 0) == 16
