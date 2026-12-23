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


def refine_quotient_hierarchy(
    coordinates, features, groups, *, random_state=None, antifold_weight=0.0, edges=None,
    false_neighbor_weight=0.0, false_neighbor_radius_multiplier=3.0,
):
    """Preserve feature-space groups on coarse nodes without changing membership."""
    if len(coordinates) < 3 or len(groups) <= len(coordinates):
        return None
    if not np.isfinite(coordinates).all():
        return None
    means = aggregate_features_by_group(features, groups)
    grouping = _group_constraints(means, random_state)
    folds = np.empty((0, 4), dtype=np.float64)
    if antifold_weight and edges is not None:
        from ._coarse_antifold import coarse_contact_triplets

        folds = coarse_contact_triplets(coordinates, means, edges)
    if not len(grouping) and not len(folds) and not false_neighbor_weight:
        return None

    center = coordinates.mean(axis=0, dtype=np.float64)
    z0 = coordinates.astype(np.float64) - center
    scale = max(float(np.sqrt(np.square(z0).mean())), 1e-6)
    z0 /= scale
    false_pairs = None
    if false_neighbor_weight:
        from ._coarse_false_neighbors import coarse_false_neighbor_loss, coarse_false_neighbor_pairs

        candidates = coarse_false_neighbor_pairs(z0, means, radius_multiplier=false_neighbor_radius_multiplier)
        if len(candidates[0]):
            false_pairs = candidates
    if not len(grouping) and not len(folds) and false_pairs is None:
        return None
    pull = .35
    group_weight = .25
    margin = .10

    def objective(flat):
        z = flat.reshape(z0.shape)
        loss, grad = _loss_and_gradient(z, grouping, margin)
        value, gradient = group_weight * loss, group_weight * grad
        if len(folds):
            fold_loss, fold_gradient = _loss_and_gradient(z, folds, margin)
            value += antifold_weight * fold_loss
            gradient += antifold_weight * fold_gradient
        if false_pairs is not None:
            false_loss, false_gradient = coarse_false_neighbor_loss(z, false_pairs)
            value += false_neighbor_weight * false_loss
            gradient += false_neighbor_weight * false_gradient
        delta = z - z0
        return value + pull * np.square(delta).mean(), (
            gradient + 2 * pull / z0.size * delta
        ).ravel()

    before, _ = _loss_and_gradient(z0, grouping, margin)
    after = before
    objective_before = objective(z0.ravel())[0] if len(folds) or false_pairs is not None else group_weight * before
    if objective_before > 0:
        result = minimize(
            objective, z0.ravel(), jac=True, method="L-BFGS-B",
            options={"maxiter": 100, "ftol": 1e-9},
        )
        delta = result.x.reshape(z0.shape)
        if np.isfinite(delta).all() and np.isfinite(result.fun) and result.fun <= objective_before:
            after, _ = _loss_and_gradient(delta, grouping, margin)
            coordinates[:] = delta * scale + center
    diagnostics = {"nodes": len(z0), "hierarchy_comparisons": len(grouping),
                   "hierarchy_before": float(before), "hierarchy_after": float(after)}
    if antifold_weight:
        diagnostics["antifold_triplets"] = len(folds)
        diagnostics["antifold_before"] = float(_loss_and_gradient(z0, folds, margin)[0])
        fitted = (coordinates.astype(np.float64) - center) / scale
        diagnostics["antifold_after"] = float(_loss_and_gradient(fitted, folds, margin)[0])
    if false_neighbor_weight:
        diagnostics["false_neighbor_pairs"] = 0 if false_pairs is None else len(false_pairs[0])
        diagnostics["false_neighbor_before"] = 0.0
        diagnostics["false_neighbor_after"] = 0.0
        if false_pairs is not None:
            fitted = (coordinates.astype(np.float64) - center) / scale
            diagnostics["false_neighbor_before"] = coarse_false_neighbor_loss(z0, false_pairs)[0]
            diagnostics["false_neighbor_after"] = coarse_false_neighbor_loss(fitted, false_pairs)[0]
    return diagnostics
