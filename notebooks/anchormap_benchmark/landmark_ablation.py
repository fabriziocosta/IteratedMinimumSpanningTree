"""Notebook-only intervention on the final CPU IMSTE optimization stage."""
from __future__ import annotations

from dataclasses import dataclass
from unittest.mock import patch

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

try:
    from . import benchmark_common as bc
except ImportError:
    import benchmark_common as bc


@dataclass(frozen=True)
class LandmarkPairs:
    left: np.ndarray
    right: np.ndarray
    target: np.ndarray
    finite_fraction: float


def select_anchors(n, count=32, seed=23):
    if not 2 <= count <= n - 25:
        raise ValueError("Need at least two landmarks and at least 25 non-landmark rows")
    anchors = np.sort(np.random.default_rng(seed).choice(n, count, replace=False))
    return anchors, np.setdiff1d(np.arange(n), anchors)


def make_pairs(X, anchors, remaining, target="euclidean", neighbors=15, per_anchor=256, seed=23):
    """Use the same proposed pairs for both targets; skip unreachable geodesics."""
    rng = np.random.default_rng(seed)
    count = min(len(remaining), per_anchor)
    right = np.concatenate([rng.choice(remaining, count, replace=False) for _ in anchors])
    left = np.repeat(anchors, count)
    if target == "euclidean":
        distance = bc._pair_distances(X, left, right)
    elif target == "geodesic":
        dist, near = bc.neighbors(X, np.arange(len(X)), neighbors, distances=True)
        graph = csr_matrix((np.maximum(dist, 1e-12).ravel(),
                            (np.repeat(np.arange(len(X)), neighbors), near.ravel())),
                           shape=(len(X), len(X)))
        # Union graph with symmetric Euclidean edge length.
        graph = graph.maximum(graph.T)
        paths = dijkstra(graph, directed=False, indices=anchors)
        distance = paths[np.repeat(np.arange(len(anchors)), count), right]
    else:
        raise ValueError(f"Unknown landmark target: {target}")
    ok = np.isfinite(distance)
    if ok.sum() < 2 or np.ptp(distance[ok]) == 0:
        raise ValueError(f"{target}: insufficient variation in finite landmark distances")
    return LandmarkPairs(left[ok], right[ok], distance[ok], float(ok.mean()))


def correlation_step_gradient(Y, left, right, target):
    """Return loss 1-Pearson(distance(Y), target) and its coordinate gradient."""
    diff = np.asarray(Y[left] - Y[right], dtype=np.float64)
    distance = np.sqrt(np.einsum("ij,ij->i", diff, diff) + 1e-12)
    a = distance - distance.mean()
    b = target - target.mean()
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    gradient = np.zeros(Y.shape, dtype=np.float64)
    if min(na, nb) < 1e-12:
        return 1.0, gradient
    rho = np.dot(a, b) / (na * nb)
    # Centered terms sum to zero, so the derivative through centering cancels.
    w = (rho * a / na**2 - b / (na * nb)) / distance
    pair_gradient = w[:, None] * diff
    for c in range(Y.shape[1]):
        gradient[:, c] = (np.bincount(left, pair_gradient[:, c], minlength=len(Y))
                          - np.bincount(right, pair_gradient[:, c], minlength=len(Y)))
    return float(1 - rho), gradient


def fit_variant(X, seed, pairs=None, *, weight=1.0, fade=0.2, pair_batch=2048,
                overrides=None, threads=1):
    """Alternate stock graph-SGD with a landmark gradient; never patch production code."""
    import imste._estimator as estimator_module

    if weight < 0 or not 0 <= fade <= 1 or pair_batch < 2:
        raise ValueError("Invalid landmark weight, fade, or pair batch")
    if pairs is None or weight == 0:
        return bc.fit_embedding("imste", X, seed, threads, overrides), []
    original = estimator_module.optimize_embedding
    rng = np.random.default_rng(seed + 6151)
    trace = []

    def with_landmarks(Y, edges, ranks, **kwargs):
        # timing_callback is supplied only to the final, full-resolution CPU
        # optimizer. Earlier multilevel initialization is left untouched.
        if kwargs.get("timing_callback") is None:
            return original(Y, edges, ranks, **kwargs)
        previous = kwargs.get("progress_callback")
        learning_rate = kwargs["learning_rate"]

        def on_epoch(epoch, total):
            # Use the stock learning-rate decay, plus an optional terminal fade.
            fraction = (epoch - 1) / max(total, 1)
            strength = 1.0 if fade == 0 else min(1., (1 - fraction) / fade)
            choice = rng.choice(len(pairs.target), min(pair_batch, len(pairs.target)), replace=False)
            loss, g = correlation_step_gradient(Y, pairs.left[choice], pairs.right[choice],
                                                 pairs.target[choice])
            # The correlation is scale-invariant. Multiply by mean square
            # radius to make the positional update scale with the map.
            radius2 = float(np.mean(np.sum((Y - Y.mean(axis=0))**2, axis=1)))
            step = learning_rate * weight * len(Y) * radius2 * strength * (1 - fraction) * g
            # Limit any single row's displacement relative to map scale.
            limit = .10 * np.sqrt(radius2)
            norms = np.linalg.norm(step, axis=1)
            step *= np.minimum(1., limit / np.maximum(norms, 1e-12))[:, None]
            Y[:] -= step.astype(Y.dtype)
            trace.append((epoch, loss))
            if previous is not None:
                previous(epoch, total)

        kwargs["progress_callback"] = on_epoch
        return original(Y, edges, ranks, **kwargs)

    with patch.object(estimator_module, "optimize_embedding", with_landmarks):
        Y = bc.fit_embedding("imste", X, seed, threads, overrides)
    if not trace:
        raise RuntimeError("Landmark hook did not run. Verify the final CPU optimizer interface.")
    return Y, trace


def swiss_intrinsic(n):
    """Intrinsic (arc length, height) of the unrolled surface, in input row order."""
    from sklearn.datasets import make_swiss_roll
    X, t = make_swiss_roll(20000, noise=0.0, random_state=0)
    rows = bc.indices(len(X), n, 0)
    u = .5 * (t * np.sqrt(1. + t*t) + np.arcsinh(t))
    return np.column_stack((u[rows], X[rows, 1]))
