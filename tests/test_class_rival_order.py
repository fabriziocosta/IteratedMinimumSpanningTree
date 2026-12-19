import numpy as np
import pytest
from scipy import sparse

from imste import class_rival_order, class_rival_ranks


def test_identical_and_reversed_class_rival_order():
    X = [[0], [2], [3]]
    y = ["a", "b", "c"]
    same = class_rival_order(X, X, y, n_neighbors=1)
    assert same.score == 1
    assert same.mean_absolute_rank_shift == 0
    assert np.isnan(np.diag(same.reference.ranks)).all()
    assert not same.reference.ranks.flags.writeable
    opposite = class_rival_order(X, [[2], [0], [3]], y, n_neighbors=1)
    assert opposite.score == 0
    np.testing.assert_array_equal(opposite.per_class_score, [0, 0, 0])
    np.testing.assert_array_equal(opposite.comparable_pairs, [1, 1, 1])
    assert opposite.mean_absolute_rank_shift == 1


def test_reference_and_projected_ties_are_distinguished():
    labels = [0, 1, 2]
    r = class_rival_order([[0], [2], [3]], [[0], [0], [0]], labels, n_neighbors=1)
    assert r.score == .5
    np.testing.assert_array_equal(r.embedding_ties, [1, 1, 1])
    r = class_rival_order([[0], [1], [2]], [[0], [1], [2]], labels, n_neighbors=1)
    np.testing.assert_array_equal(r.reference_ties, [0, 1, 0])
    assert np.isnan(r.per_class_score[1])
    assert r.score == 1
    r = class_rival_order([[0], [0], [0]], [[0], [1], [2]], labels, n_neighbors=1)
    assert np.isnan(r.score)
    np.testing.assert_array_equal(r.comparable_pairs, [0, 0, 0])


def test_sample_is_used_as_both_queries_and_reference_pool():
    X = np.array([[0], [1], [3], [3.5], [8], [8.5]])
    y = np.repeat(["a", "b", "c"], 2)
    rows = [4, 2, 0]
    sampled = class_rival_ranks(X, y, n_neighbors=1, sample_indices=rows)
    subset = class_rival_ranks(X[rows], y[rows], n_neighbors=1)
    np.testing.assert_array_equal(sampled.ranks, subset.ranks)
    np.testing.assert_array_equal(sampled.sample_indices, [0, 2, 4])
    np.testing.assert_array_equal(sampled.class_counts, [1, 1, 1])
    profile = class_rival_ranks(X, y, n_neighbors=1, sample_indices=[1, 3, 5])
    with pytest.raises(ValueError, match="sampled rows and labels"):
        sampled.compare(profile)


def test_row_order_is_stable_and_sparse_cosine_supported():
    X = np.array([[1, 0, 0], [1, .1, 0], [.5, 1, 0], [.6, 1, 0], [0, 0, 1], [0, .1, 1]])
    y = ["z", "z", "a", "a", "k", "k"]
    ref = class_rival_ranks(X, y, metric="cosine", n_neighbors=2)
    sp = class_rival_ranks(sparse.csr_matrix(X), y, metric="cosine", n_neighbors=2)
    perm = [3, 4, 0, 5, 1, 2]
    shuffled = class_rival_ranks(X[perm], np.asarray(y)[perm], metric="cosine", n_neighbors=2)
    np.testing.assert_array_equal(ref.classes, ["a", "k", "z"])
    np.testing.assert_array_equal(ref.ranks, shuffled.ranks)
    np.testing.assert_array_equal(ref.ranks, sp.ranks)
    assert ref.compare(sp).score == 1


@pytest.mark.parametrize("kwargs,match", [
    ({"sample_indices": [0, 0, 2, 4]}, "duplicate"),
    ({"sample_indices": [0, 2, 6]}, "out-of-range"),
    ({"sample_indices": [0., 2., 4.]}, "integer"),
    ({"sample_indices": [0, 2]}, "too few"),
    ({"n_neighbors": True}, "positive integer"),
    ({"aggregation": "mode"}, "mean.*median"),
    ({"metric": "precomputed"}, "precomputed"),
])
def test_invalid_settings(kwargs, match):
    with pytest.raises(ValueError, match=match):
        class_rival_ranks(np.arange(6).reshape(-1, 1), [0,0,1,1,2,2],
                          **({"n_neighbors":1} | kwargs))


def test_median_and_reference_profile_reuse():
    X = np.arange(8).reshape(-1,1)
    y = np.repeat(np.arange(4),2)
    med = class_rival_ranks(X,y,n_neighbors=2,aggregation="median")
    assert med.compare(med).score == 1
    mean = class_rival_ranks(X,y,n_neighbors=2)
    with pytest.raises(ValueError,match="aggregation"):
        med.compare(mean)
    with pytest.raises(ValueError,match="tie_tolerance"):
        med.compare(med,tie_tolerance=-1)
    with pytest.raises(ValueError,match="one label per row"):
        class_rival_order(X, X[:-1], y, n_neighbors=1)
    with pytest.raises(ValueError,match="finite real"):
        class_rival_ranks(X, [0,0,1,1,2,2,3,np.nan], n_neighbors=1)


def test_rank_strips_use_given_axes_and_mark_ties():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from imste.visualization import plot_class_rival_order

    x = [[0], [2], [3]]
    y = ["a", "b", "c"]
    results = {"Collapse": class_rival_order(x, [[0], [0], [0]], y, n_neighbors=1)}
    fig, ax = plt.subplots()
    try:
        assert plot_class_rival_order(results, "a", ax=ax) == (fig, ax)
        assert [t.get_text() for t in ax.get_yticklabels()] == ["Original space", "Collapse"]
        assert [t.get_text() for t in ax.texts].count("=") == 1
        assert len(ax.patches) == 4
        fig.canvas.draw()
        with pytest.raises(ValueError, match="Unknown source class"):
            plot_class_rival_order(results, "d", ax=ax)
        other = class_rival_order([[2], [0], [3]], x, y, n_neighbors=1)
        with pytest.raises(ValueError, match="same original"):
            plot_class_rival_order({**results, "Other": other}, "a", ax=ax)
    finally:
        plt.close(fig)
