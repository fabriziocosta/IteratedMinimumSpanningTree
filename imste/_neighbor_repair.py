"""Single simultaneous centroid repair for strays in a completed 2D layout."""
from __future__ import annotations

import numpy as np
from scipy.sparse import issparse
from scipy.spatial import cKDTree
from sklearn.neighbors import NearestNeighbors


def _exact_feature_neighbors(X, k, metric, rows=None):
    index = NearestNeighbors(n_neighbors=k + 1, algorithm="brute", metric=metric, n_jobs=1).fit(X)
    if rows is None:
        rows = np.arange(X.shape[0])
    result = np.empty((len(rows), k), dtype=np.intp)
    batch = min(1024, max(1, 1_000_000 // (k + 1)))
    for lo in range(0, len(rows), batch):
        selected = rows[lo:lo + batch]
        distances, ids = index.kneighbors(X[selected])
        distances[ids == selected[:, None]] = np.inf
        order = np.lexsort((ids, distances), axis=1)[:, :k]
        result[lo:lo + len(selected)] = np.take_along_axis(ids, order, axis=1)
    return result


def feature_neighbors(X, k, metric, random_state):
    """Bound exact-query batches; use approximate candidates on large dense inputs."""
    if X.shape[0] <= 20_000 or k > 128 or issparse(X) or metric != "euclidean":
        return _exact_feature_neighbors(X, k, metric)
    from rinnd import RINND

    features = np.ascontiguousarray(X, dtype=np.float32)
    index = RINND(features, n_neighbors=k + 1, metric="euclidean", n_jobs=-1,
                  random_state=random_state)
    ids, distances = map(np.asarray, index.neighbor_graph)
    rows = np.arange(len(features))[:, None]
    valid = (ids >= 0) & (ids < len(features)) & (ids != rows) & np.isfinite(distances)
    order = np.lexsort((ids, np.where(valid, distances, np.inf)), axis=1)[:, :k]
    result = np.take_along_axis(ids, order, axis=1).astype(np.intp)
    good = np.take_along_axis(valid, order, axis=1).all(axis=1)
    # Invalid or duplicate candidates must not masquerade as reciprocal links.
    good &= ~np.any(np.diff(np.sort(result, axis=1), axis=1) == 0, axis=1)
    if not good.all():
        result[~good] = _exact_feature_neighbors(X, k, metric, np.flatnonzero(~good))
    return result


def layout_neighbors(xy, k):
    """Exact 2D top-k; break ties by row ID and exclude self."""
    xy = np.asarray(xy, dtype=np.float64)
    n = len(xy)
    tree = cKDTree(xy)
    distances, ids = tree.query(xy, k=min(n, k + 2))
    distances[ids == np.arange(n)[:, None]] = np.inf
    order = np.lexsort((ids, distances), axis=1)
    nn = np.take_along_axis(ids, order[:, :k], axis=1)
    if n == k + 1:
        return nn
    distances = np.take_along_axis(distances, order, axis=1)
    cutoff = distances[:, k - 1]
    tied = np.isclose(cutoff, distances[:, k], rtol=1e-12, atol=1e-14)
    # Points stacked at one position share a search; no repeated scan of a stack.
    tied_rows = np.flatnonzero(tied)
    positions, group = np.unique(xy[tied_rows], axis=0, return_inverse=True)
    grouped = np.argsort(group, kind="stable")
    stops = np.r_[0, np.cumsum(np.bincount(group, minlength=len(positions)))]
    for g, position in enumerate(positions):
        rows = tied_rows[grouped[stops[g]:stops[g + 1]]]
        radius = cutoff[rows[0]]
        tol = 1e-14 + radius * 1e-12
        nearby = np.asarray(tree.query_ball_point(position, radius + tol), dtype=np.intp)
        dist = np.linalg.norm(xy[nearby] - position, axis=1)
        inner = dist < radius - tol
        ranked = np.r_[nearby[inner][np.lexsort((nearby[inner], dist[inner]))],
                       np.sort(nearby[~inner])][:k + 1]
        for row in rows:
            nn[row] = ranked[ranked != row][:k]
    return nn


def mutual_links(nn):
    """Keep an arc only if its reverse is also in the neighbour table."""
    n, k = nn.shape
    if n * n > np.iinfo(np.int64).max:
        return [set(j for j in row if i in nn[j]) for i, row in enumerate(nn)]
    src = np.repeat(np.arange(n, dtype=np.int64), k)
    dst = nn.astype(np.int64, copy=False).ravel()
    codes = src * n + dst
    reciprocal = np.isin(dst * n + src, codes, assume_unique=True).reshape(nn.shape)
    return [set(row[mask]) for row, mask in zip(nn, reciprocal)]


def _connected(anchors, links):
    seen = {min(anchors)}
    pending = list(seen)
    while pending:
        extra = (anchors & links[pending.pop()]) - seen
        seen.update(extra)
        pending.extend(extra)
    return seen == anchors


def centroid_repair(X, xy, *, k, min_mutual, metric, random_state):
    """Move only points with no surviving reciprocal links and coherent anchors."""
    if len(xy) <= k or np.all(xy == xy[0]):
        return xy, 0
    original = mutual_links(feature_neighbors(X, k, metric, random_state))
    projected = mutual_links(layout_neighbors(xy, k))
    out = xy.copy()
    for i, anchors in enumerate(original):
        if len(anchors) >= min_mutual and not anchors & projected[i] and _connected(anchors, projected):
            out[i] = xy[sorted(anchors)].mean(axis=0, dtype=np.float64)
    return out, int(np.count_nonzero(np.any(out != xy, axis=1)))
