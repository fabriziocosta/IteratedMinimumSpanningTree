"""Optional post-fit pull toward denser direct spanning-tree neighbours."""
from __future__ import annotations

import numpy as np
from scipy.sparse import issparse
from scipy.spatial import cKDTree
from sklearn.neighbors import NearestNeighbors


def feature_radius(X, metric: str, seed: int | None, k: int) -> np.ndarray:
    """Distance to the kth neighbour; a larger radius means lower density."""
    if X.shape[0] <= 5000 or k > 128 or issparse(X) or metric != "euclidean":
        index = NearestNeighbors(n_neighbors=k + 1, algorithm="brute", metric=metric, n_jobs=1).fit(X)
        # Query explicitly in bounded batches; the extra slot accounts for self.
        batch_size = min(1024, max(1, 1_000_000 // (k + 1)))
        radius = np.empty(X.shape[0], dtype=np.float64)
        for lo in range(0, len(radius), batch_size):
            sl = slice(lo, lo + batch_size)
            radius[sl] = index.kneighbors(X[sl])[0][:, -1]
        return radius

    from rinnd import RINND

    X = np.ascontiguousarray(X, dtype=np.float32)
    index = RINND(X, n_neighbors=k + 1, metric="euclidean", n_jobs=-1,
                  random_state=seed)
    ids, distances = map(np.asarray, index.neighbor_graph)
    rows = np.arange(X.shape[0])
    good = (ids >= 0) & (ids < len(X)) & (ids != rows[:, None]) & np.isfinite(distances)
    order = np.argsort(np.where(good, distances, np.inf), axis=1)
    at_k = order[:, k - 1]
    if not good[rows, at_k].all():
        raise ValueError("Density search did not return enough neighbours.")
    neighbour = ids[rows, at_k]
    radius = np.empty(len(X), dtype=np.float32)
    for lo in range(0, len(X), 4096):
        sl = slice(lo, lo + 4096)
        radius[sl] = np.linalg.norm(X[neighbour[sl]] - X[sl], axis=1)
    return radius


def compact_layout(X, xy, edges, *, k, metric, random_state):
    """Move rows simultaneously using original-space density."""
    n_candidates = len(xy) if len(xy) > k else 0
    if not n_candidates or not len(edges):
        return xy, 0, 0

    radius = feature_radius(X, metric, random_state, k)
    edges = np.asarray(edges, dtype=np.intp)
    left, right = edges.T
    forward = radius[right] < radius[left]
    reverse = radius[left] < radius[right]
    src, dst = np.concatenate((edges[forward], edges[reverse, ::-1])).T
    if not len(src):
        return xy, n_candidates, 0
    order = np.lexsort((dst, radius[dst], src))
    src, dst = src[order], dst[order]
    first = np.r_[True, src[1:] != src[:-1]]
    src, dst = src[first], dst[first]
    # Deduplicate positions once so k=2 finds the first strictly positive
    # distance, even when many rows are stacked on a target.
    positions, position_ids = np.unique(xy, axis=0, return_inverse=True)
    if len(positions) < 2:
        return xy, n_candidates, 0
    targets, target_ids = np.unique(position_ids[dst], return_inverse=True)
    distances, _ = cKDTree(positions).query(positions[targets], k=2)
    stopping_radius = distances[target_ids, 1]
    delta = xy[src].astype(np.float64) - xy[dst]
    distance = np.linalg.norm(delta, axis=1)
    move = distance > stopping_radius
    out = xy.copy()
    out[src[move]] = xy[dst[move]] + delta[move] * (
        stopping_radius[move] / distance[move]
    )[:, None]
    moved = np.count_nonzero(np.any(out[src[move]] != xy[src[move]], axis=1))
    return out, n_candidates, int(moved)
