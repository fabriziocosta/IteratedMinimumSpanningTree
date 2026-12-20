from unittest.mock import patch

import numpy as np
from scipy.optimize import check_grad
from scipy.sparse import csr_matrix

from imste import IteratedMinimumSpanningTreeEmbedder as IMSTE
from imste._hierarchy_ordinal import _constraints, _loss_and_gradient, refine_quotient_order


def test_reversal_loss_has_correct_gradient_and_does_not_touch_correct_orders():
    x = np.array([[0., 0.], [1., .3], [.2, -.1]])
    T = np.array([[0, 1, 2, .3]])
    err = check_grad(lambda v: _loss_and_gradient(v.reshape(3, 2), T)[0],
                     lambda v: _loss_and_gradient(v.reshape(3, 2), T)[1].ravel(),
                     x.ravel())
    assert err < 1e-5
    x[[1, 2]] = x[[2, 1]]
    loss, grad = _loss_and_gradient(x, T)
    assert loss == 0.
    np.testing.assert_array_equal(grad, 0.)


def test_group_order_is_label_free_sparse_compatible_and_lowers_loss():
    x = np.repeat(np.array([[0., 0.], [1., 0.], [6., 0.], [9., 1.]]), 3, axis=0)
    groups = np.repeat(np.arange(4), 3)
    T = _constraints(x, groups, 0)
    np.testing.assert_allclose(T, _constraints(csr_matrix(x), groups, 0))
    y = np.array([[0., 0.], [9., 1.], [6., 0.], [1., 0.]])
    report = refine_quotient_order(y, x, groups, random_state=0)
    assert report['nodes'] == 4 and report['comparisons'] > 0
    assert report['after'] < report['before']


def test_default_path_applies_to_all_coarse_levels_and_not_to_full_graph():
    x = np.random.default_rng(6).normal(size=(240, 3))
    kw = dict(n_msts=1, n_epochs=2, neighbor_repair=False, random_state=7,
              multilevel_base_size=8, multilevel_reduction_ratio=3, device="cpu")
    calls = []

    def measure(coordinates, features, groups, **options):
        calls.append((len(coordinates), len(groups)))
        return refine_quotient_order(coordinates, features, groups, **options)

    with patch("imste._hierarchy_ordinal.refine_quotient_order", side_effect=measure):
        fitted = IMSTE(**kw).fit(x)
    assert len(calls) >= 2
    assert all(nodes < rows == len(x) for nodes, rows in calls)
    assert len(fitted.hierarchy_ordinal_levels_) == sum(n >= 3 for n, _ in calls)
    assert "density_compaction" not in fitted.get_params()
    with patch("imste._hierarchy_ordinal.refine_quotient_order", side_effect=AssertionError("should skip")):
        fitted.set_params(multilevel_init=False).fit(x)
        assert fitted.hierarchy_ordinal_levels_ == []
        IMSTE(**(kw | dict(init_coordinates=x[:, :2]))).fit(x)
