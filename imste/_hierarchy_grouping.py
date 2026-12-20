"""Label-free multiscale grouping on existing graph quotients."""
from __future__ import annotations

import numpy as np
from numba import njit
from scipy.optimize import minimize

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


def refine_quotient_hierarchy(coordinates, features, groups, *, random_state=None):
    """Preserve feature-space groups on coarse nodes without changing membership."""
    if len(coordinates) < 3 or len(groups) <= len(coordinates):
        return None
    if not np.isfinite(coordinates).all():
        return None
    means = aggregate_features_by_group(features, groups)
    grouping = _group_constraints(means, random_state)
    if not len(grouping):
        return None

    center = coordinates.mean(axis=0, dtype=np.float64)
    z0 = coordinates.astype(np.float64) - center
    scale = max(float(np.sqrt(np.square(z0).mean())), 1e-6)
    z0 /= scale
    pull = .35
    group_weight = .25
    margin = .10

    def objective(flat):
        z = flat.reshape(z0.shape)
        loss, grad = _loss_and_gradient(z, grouping, margin)
        delta = z - z0
        return group_weight * loss + pull * np.square(delta).mean(), (
            group_weight * grad + 2 * pull / z0.size * delta
        ).ravel()

    before, _ = _loss_and_gradient(z0, grouping, margin)
    after = before
    if before > 0:
        result = minimize(
            objective, z0.ravel(), jac=True, method="L-BFGS-B",
            options={"maxiter": 100, "ftol": 1e-9},
        )
        delta = result.x.reshape(z0.shape)
        if np.isfinite(delta).all() and np.isfinite(result.fun) and result.fun <= group_weight * before:
            after, _ = _loss_and_gradient(delta, grouping, margin)
            coordinates[:] = delta * scale + center
    return {"nodes": len(z0), "hierarchy_comparisons": len(grouping),
            "hierarchy_before": float(before), "hierarchy_after": float(after)}
