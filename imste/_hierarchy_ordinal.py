"""Label-free ordering of existing graph quotients before uncoarsening."""
from __future__ import annotations

import numpy as np
from numba import njit
from scipy.optimize import minimize
from scipy.sparse import issparse
from scipy.spatial.distance import cdist
from sklearn.neighbors import NearestNeighbors

from ._multilevel import aggregate_features_by_group
from .metrics import _hierarchy_cluster_counts, _hierarchy_partitions


@njit(cache=True)
def _loss_and_gradient(coordinates, constraints, margin=0.):
    grad = np.zeros_like(coordinates)
    loss = 0.0
    for row in constraints:
        i, a, b = int(row[0]), int(row[1]), int(row[2])
        xa = coordinates[i] - coordinates[a]
        xb = coordinates[i] - coordinates[b]
        da = np.dot(xa, xa) + 1e-5
        db = np.dot(xb, xb) + 1e-5
        reversal = .5 * np.log(da / db) + margin
        if reversal <= 0:
            continue
        weight = min(row[3] / .18, 1.)
        loss += .5 * weight * reversal * reversal
        ga = weight * reversal * xa / da
        gb = weight * reversal * xb / db
        grad[i] += ga - gb
        grad[a] -= ga
        grad[b] += gb
    return loss / max(1, len(constraints)), grad / max(1, len(constraints))


def _constraints(features, groups, seed, *, means=None):
    rng = np.random.default_rng(seed)
    n = int(groups.max()) + 1
    if n < 3:
        return np.empty((0, 4), dtype=np.float64)
    if means is None:
        means = aggregate_features_by_group(features, groups)
    # Use the exact short-list. Bound temporary memory for large quotients.
    if n <= 2048 and not issparse(means):
        distance = cdist(means, means)
        np.fill_diagonal(distance, np.inf)
        order = np.argsort(distance, axis=1)
    else:
        order = NearestNeighbors(n_neighbors=min(n - 1, 128)).fit(means).kneighbors(
            return_distance=False
        )
        # Preserve the column convention used by the exact small-graph path.
        order = np.column_stack((order, np.arange(n)))
    members = np.argsort(groups, kind="stable")
    counts = np.bincount(groups, minlength=n)
    bounds = np.r_[0, counts.cumsum()]
    picked = np.stack([
        rng.choice(members[bounds[i]:bounds[i + 1]], 5, replace=counts[i] < 5)
        for i in range(n)
    ])

    # Compare member distances, not distances between class/group averages.
    # Break the work into small blocks instead of materializing all pairs.
    def near_distances(source, target):
        distances = np.empty(len(source))
        batch = max(1, min(128, 262_144 // (25 * features.shape[1])))
        for begin in range(0, len(source), batch):
            idx = slice(begin, begin + batch)
            a = features[picked[source[idx]].ravel()]
            b = features[picked[target[idx]].ravel()]
            if issparse(features):
                a, b = a.toarray(), b.toarray()
            a = np.asarray(a).reshape(-1, 5, features.shape[1])
            b = np.asarray(b).reshape(-1, 5, features.shape[1])
            matrix = np.linalg.norm(a[:, :, None] - b[:, None, :], axis=-1)
            distances[idx] = np.sort(matrix, axis=2)[:, :, :3].mean(axis=(1, 2))
        return distances

    constraints = []
    for lo, hi, farther, bound in ((0, 8, 8, 24), (3, 16, 16, 60), (12, 42, 42, 128)):
        if farther >= n - 1:
            if lo == 0 and n >= 3:
                hi = farther = max(1, (n - 1) // 2)
            else:
                continue
        i = np.repeat(np.arange(n), 24)
        a = order[i, rng.integers(lo, min(hi, n - 1), len(i))]
        b = order[i, rng.integers(farther, min(bound, n - 1), len(i))]
        da, db = near_distances(i, a), near_distances(i, b)
        swap = da > db
        gap = np.log((np.maximum(da, db) + 1e-8) / (np.minimum(da, db) + 1e-8))
        valid = np.isfinite(gap) & (gap > .035)
        constraints.append(np.column_stack((
            i[valid], np.where(swap, b, a)[valid], np.where(swap, a, b)[valid],
            np.minimum(gap[valid], .35),
        )))
    return np.ascontiguousarray(np.concatenate(constraints), dtype=np.float64)


def _group_constraints(means, seed):
    """Balanced same-group versus other-group comparisons at each tree cut.

    Large quotients use a bounded set of supernodes for the exact reference
    hierarchy. No class labels or map coordinates are used to pick triplets.
    """
    rng = np.random.default_rng(seed)
    n = means.shape[0]
    sample = (np.arange(n) if n <= 2048 else
              np.sort(rng.choice(n, size=2048, replace=False)))
    levels = _hierarchy_cluster_counts(None, len(sample))
    partitions, collapsed = _hierarchy_partitions(means[sample], levels)
    if collapsed:
        return np.empty((0, 4), dtype=np.float64)
    result = []
    for assigned in partitions.T:
        blocks = []
        for label in np.unique(assigned):
            members = np.flatnonzero(assigned == label)
            outside = np.flatnonzero(assigned != label)
            if len(members) < 2 or not len(outside):
                continue
            # Pick a different group member using nonzero cyclic offsets.
            anchor = np.repeat(np.arange(len(members)), 4)
            friend = (anchor + rng.integers(1, len(members), len(anchor))) % len(members)
            rival = rng.choice(outside, len(anchor))
            blocks.append(np.column_stack((sample[members[anchor]], sample[members[friend]],
                                           sample[rival], np.full(len(anchor), .18))))
        if blocks:
            result.append(np.concatenate(blocks))
    return (np.ascontiguousarray(np.concatenate(result), dtype=np.float64) if result
            else np.empty((0, 4), dtype=np.float64))


def refine_quotient_order(coordinates, features, groups, *, random_state=None):
    """Optimize distance order and multiscale grouping on coarse nodes only."""
    if len(coordinates) < 3 or len(groups) <= len(coordinates):
        return None
    if not np.isfinite(coordinates).all():
        return None
    means = aggregate_features_by_group(features, groups)
    constraints = _constraints(features, groups, random_state, means=means)
    grouping = _group_constraints(means, random_state)
    if not len(constraints) and not len(grouping):
        return None
    center = coordinates.mean(axis=0, dtype=np.float64)
    z0 = coordinates.astype(np.float64) - center
    scale = max(float(np.sqrt(np.square(z0).mean())), 1e-6)
    z0 /= scale
    n = len(z0)
    pull = .35
    group_weight = .25
    # ARI on hard clustering cuts is not differentiable. Enforce the same
    # comparisons smoothly, with a small relative distance margin.
    margin = .10

    def terms(z):
        ordinal, ordinal_grad = _loss_and_gradient(z, constraints)
        hierarchy, hierarchy_grad = _loss_and_gradient(z, grouping, margin)
        return ordinal, hierarchy, ordinal_grad + group_weight * hierarchy_grad

    def objective(flat):
        z = flat.reshape(z0.shape)
        ordinal, hierarchy, grad = terms(z)
        delta = z - z0
        return ordinal + group_weight * hierarchy + pull * np.square(delta).mean(), (
            grad + 2 * pull / z0.size * delta
        ).ravel()

    before, hier_before, _ = terms(z0)
    loss_before = before + group_weight * hier_before
    after, hier_after = before, hier_before
    if loss_before > 0:
        result = minimize(
            objective, z0.ravel(), jac=True, method="L-BFGS-B",
            options={"maxiter": 100, "ftol": 1e-9},
        )
        delta = result.x.reshape(z0.shape)
        if np.isfinite(delta).all() and np.isfinite(result.fun) and result.fun <= loss_before:
            after, hier_after, _ = terms(delta)
            coordinates[:] = delta * scale + center
    return {"nodes": n, "comparisons": len(constraints), "before": float(before),
            "after": float(after), "hierarchy_comparisons": len(grouping),
            "hierarchy_before": float(hier_before), "hierarchy_after": float(hier_after)}
