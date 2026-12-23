"""Fixed false-contact constraints for coarse map refinement."""
from __future__ import annotations

import numpy as np

from .metrics import false_neighbor_rate


def coarse_false_neighbor_pairs(z, means, *, radius_multiplier=3.0, max_anchors=2048):
    """Mine directed false links once; return unique pairs and distance margins."""
    n = len(z)
    empty = (np.empty(0, dtype=int), np.empty(0, dtype=int), np.empty(0))
    if n < 4:
        return empty
    k = min(6, n - 1)
    kr = min(5, max(1, (n - 1) // 3))
    anchors = np.linspace(0, n - 1, min(n, max_anchors), dtype=int)
    result = false_neighbor_rate(
        means, z, n_neighbors=k, n_reference_neighbors=kr,
        radius_multiplier=radius_multiplier, sample_indices=anchors,
    )
    if not result.false_mask.any():
        return empty
    # The mapped kth-neighbour distance defines the local clearance to aim
    # beyond. Hold it fixed while optimizing so the target cannot recede.
    targets = np.maximum(
        1.10 * np.linalg.norm(z[anchors] - z[result.embedding_neighbors[:, -1]], axis=1),
        1e-3,
    )
    row, col = np.nonzero(result.false_mask)
    pairs = np.column_stack((anchors[row], result.embedding_neighbors[row, col]))
    pairs.sort(axis=1)
    pairs, inverse = np.unique(pairs, axis=0, return_inverse=True)
    margins = np.zeros(len(pairs))
    np.maximum.at(margins, inverse, targets[row])
    return pairs[:, 0], pairs[:, 1], margins


def coarse_false_neighbor_loss(z, pairs):
    """Squared hinge on the distance deficit and its analytic gradient."""
    left, right, margins = pairs
    grad = np.zeros_like(z)
    if not len(left):
        return 0.0, grad
    delta = z[left] - z[right]
    # Small smoothing constant inside the norm keeps the gradient finite.
    distance = np.sqrt(np.einsum("ij,ij->i", delta, delta) + 1e-12)
    shortfall = np.maximum(margins - distance, 0.0)
    pair_gradient = -(shortfall / distance / len(left))[:, None] * delta
    np.add.at(grad, left, pair_gradient)
    np.add.at(grad, right, -pair_gradient)
    return float(.5 * np.square(shortfall).mean()), grad


def refine_aligned_centres(coordinates, features, groups, *, weight, radius_multiplier):
    """After PCA translation, refine only centroids and lift their shifts."""
    from scipy.optimize import minimize

    from ._multilevel import aggregate_features_by_group

    centres = aggregate_features_by_group(coordinates, groups).astype(np.float64)
    means = aggregate_features_by_group(features, groups)
    offset = centres.mean(axis=0)
    scale = max(float(np.sqrt(np.square(centres - offset).mean())), 1e-6)
    z0 = (centres - offset) / scale
    pairs = coarse_false_neighbor_pairs(z0, means, radius_multiplier=radius_multiplier)
    before, _ = coarse_false_neighbor_loss(z0, pairs)
    after = before
    if before > 0:
        def objective(flat):
            z = flat.reshape(z0.shape)
            loss, grad = coarse_false_neighbor_loss(z, pairs)
            delta = z - z0
            pull = .35
            return weight * loss + pull * np.square(delta).mean(), (
                weight * grad + 2 * pull * delta / z0.size
            ).ravel()

        result = minimize(objective, z0.ravel(), jac=True, method="L-BFGS-B", options={"maxiter": 60})
        if np.isfinite(result.fun) and np.isfinite(result.x).all() and result.fun <= weight * before:
            fitted = result.x.reshape(z0.shape)
            after, _ = coarse_false_neighbor_loss(fitted, pairs)
            coordinates[:] += ((fitted - z0) * scale)[groups]
    return {"nodes": len(z0), "false_neighbor_pairs": len(pairs[0]),
            "false_neighbor_before": before, "false_neighbor_after": after}
