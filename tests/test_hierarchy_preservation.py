import numpy as np
import pytest
from scipy.sparse import csr_matrix

from imste import hierarchy_preservation, hierarchy_profile


def test_multiscale_identical_is_one_and_permuted_map_is_different():
    x = np.random.default_rng(3).normal(size=(250, 3))
    rows = np.arange(0, 250, 2)
    profile = hierarchy_profile(x, sample_indices=rows, cluster_counts=[32, 8, 16])
    good = hierarchy_preservation(x, x * 4.5 + 1., sample_indices=rows, cluster_counts=[8, 16, 32])
    assert good.score == 1 and good.n_samples == 125
    assert good.scores_by_cluster_count == {8: 1, 16: 1, 32: 1}
    bad = profile.compare(hierarchy_profile(x[::-1], sample_indices=rows[::-1], cluster_counts=[8, 16, 32]))
    assert bad.score < .10
    assert bad.score == np.mean(bad.per_scale)


def test_hierarchy_sparse_and_reference_compatibility():
    x = np.random.default_rng(8).normal(size=(90, 4))
    dense = hierarchy_profile(x)
    sparse = hierarchy_profile(csr_matrix(x))
    assert dense.compare(sparse).score == 1
    with pytest.raises(ValueError, match="same rows"):
        dense.compare(hierarchy_profile(x[:-1]))
    with pytest.raises(ValueError, match="distinct integers"):
        hierarchy_profile(x, cluster_counts=(8, 8))
    with pytest.raises(ValueError, match="duplicate rows"):
        hierarchy_profile(x, sample_indices=[1, 1, 2])


def test_hierarchy_collapsed_map_does_not_get_tie_order_credit():
    x = np.arange(36).reshape(12, 3)
    assert hierarchy_preservation(x, x * 0).score == 0
    with pytest.raises(ValueError, match="distinct sampled positions"):
        hierarchy_preservation(x * 0, x)
    assert hierarchy_preservation(x[:3], x[:3]).cluster_counts == (2,)
