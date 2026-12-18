"""Optional post-fit pull toward denser direct spanning-tree neighbours."""
from __future__ import annotations

import numpy as np
from scipy.sparse import issparse
from sklearn.neighbors import NearestNeighbors


def candidate_count(n_rows: int, sparse_fraction: float) -> int:
    return int(n_rows * sparse_fraction) if n_rows > 10 else 0


def feature_radius(X, metric: str, seed: int | None) -> np.ndarray:
    """Distance to the tenth neighbour; a larger radius means lower density."""
    k = 10
    if X.shape[0] <= 5000 or issparse(X) or metric != "euclidean":
        index = NearestNeighbors(n_neighbors=k, algorithm="brute", metric=metric, n_jobs=1)
        return index.fit(X).kneighbors()[0][:, -1]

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


def compact_layout(X, xy, edges, strength, sparse_fraction, *, metric, random_state):
    """Move selected rows simultaneously using original-space density."""
    n_candidates = candidate_count(len(xy), sparse_fraction)
    if strength is None or not n_candidates or not len(edges):
        return xy, 0, 0

    radius = feature_radius(X, metric, random_state)
    sparse = np.zeros(len(xy), dtype=bool)
    sparse[np.argsort(-radius, kind="stable")[:n_candidates]] = True
    edges = np.asarray(edges, dtype=np.intp)
    left, right = edges.T
    forward = sparse[left] & (radius[right] < radius[left])
    reverse = sparse[right] & (radius[left] < radius[right])
    src, dst = np.concatenate((edges[forward], edges[reverse, ::-1])).T
    if not len(src):
        return xy, n_candidates, 0
    order = np.lexsort((dst, radius[dst], src))
    src, dst = src[order], dst[order]
    first = np.r_[True, src[1:] != src[:-1]]
    src, dst = src[first], dst[first]
    out = xy.copy()
    out[src] += strength * (xy[dst] - xy[src])
    moved = np.count_nonzero(np.any(out[src] != xy[src], axis=1))
    return out, n_candidates, int(moved)
