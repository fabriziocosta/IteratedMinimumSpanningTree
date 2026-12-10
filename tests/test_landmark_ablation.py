import numpy as np
from scipy.optimize import approx_fprime

from notebooks.anchormap_benchmark.landmark_ablation import (
    correlation_step_gradient,
    fit_variant,
    make_pairs,
    select_anchors,
)


def test_correlation_gradient_matches_finite_differences():
    rng = np.random.default_rng(10)
    Y = rng.normal(size=(30, 2))
    l = np.repeat(np.arange(4), 26)
    r = np.tile(np.arange(4, 30), 4)
    t = rng.random(len(l))
    loss, gradient = correlation_step_gradient(Y, l, r, t)
    numeric = approx_fprime(Y.ravel(), lambda flat:
        correlation_step_gradient(flat.reshape(Y.shape), l, r, t)[0], 1e-6)
    assert np.isfinite(loss)
    assert np.allclose(gradient.ravel(), numeric, rtol=1e-4, atol=1e-7)
    assert np.allclose(gradient.sum(axis=0), 0)


def test_stock_zero_weight_and_hook_scope():
    X = np.random.default_rng(1).normal(size=(60, 4)).astype(np.float32)
    anchors, held = select_anchors(len(X), count=5)
    pairs = make_pairs(X, anchors, held, per_anchor=10)
    assert np.isin(pairs.left, anchors).all()
    assert np.isin(pairs.right, held).all()
    opts = {"n_epochs": 3, "n_msts": 2}
    base, _ = fit_variant(X, 0, overrides=opts)
    bypassed, none = fit_variant(X, 0, pairs, weight=0, overrides=opts)
    shifted, trace = fit_variant(X, 0, pairs, overrides=opts)
    again, _ = fit_variant(X, 0, overrides=opts)
    assert not none
    assert [epoch for epoch, _ in trace] == [1, 2, 3]
    assert np.array_equal(base, bypassed)
    assert not np.array_equal(base, shifted)
    assert np.array_equal(base, again)
