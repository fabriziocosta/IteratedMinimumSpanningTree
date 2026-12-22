"""Mine false contacts on a feature-aware, connected graph quotient."""
from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix, issparse
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from sklearn.neighbors import NearestNeighbors


def coarse_contact_triplets(z, means, edges, *, max_anchors=2048):
    """Return (anchor, near peer, false contact, weight), at most one per anchor."""
    n = len(z)
    if n < 16 or not len(edges) or not np.isfinite(z).all():
        return np.empty((0, 4), dtype=float)
    left, right = edges.T
    graph = csr_matrix((np.ones(2 * len(edges), dtype=bool),
                        (np.r_[left, right], np.r_[right, left])), shape=(n, n))
    _, component = connected_components(graph, directed=False)
    anchors = np.unique(np.linspace(0, n - 1, min(n, max_anchors), dtype=int))
    original = NearestNeighbors(n_neighbors=13, algorithm="brute").fit(means)
    qdist, qind = original.kneighbors(means[anchors])
    # Query the reciprocal local scale only for nodes that occur in the 2D shortlist.
    _, mapped = cKDTree(z).query(z[anchors], k=7)
    mapped = np.asarray(mapped)
    shortlist = np.unique(mapped)
    reverse = original.kneighbors(means[shortlist], return_distance=True)[0][:, -1]
    radius = np.zeros(n)
    radius[shortlist] = reverse
    rows = []
    for p, i in enumerate(anchors):
        friend = next((j for j in qind[p] if j != i), None)
        if friend is None or qdist[p,-1] <= 0:
            continue
        candidates = mapped[p][mapped[p] != i][:6]
        candidates = candidates[(candidates != friend) & (component[candidates] == component[i])]
        if not len(candidates):
            continue
        near = {int(i)}
        border = near.copy()
        for _ in range(3):
            border = {int(j) for k in border for j in graph.indices[graph.indptr[k]:graph.indptr[k+1]]} - near
            near.update(border)
            if not border or all(c in near for c in candidates):
                break
        candidates = np.array([c for c in candidates if c not in near], dtype=int)
        if not len(candidates):
            continue
        if issparse(means):
            delta = means[candidates] - means[np.full(len(candidates), i)]
            d = np.sqrt(np.asarray(delta.multiply(delta).sum(axis=1)).ravel())
        else:
            d = np.linalg.norm(means[candidates] - means[i], axis=1)
        good = candidates[d > 1.15 * np.maximum(qdist[p,-1],radius[candidates])]
        if len(good):
            rows.append((i, friend, good[0], .18))
    return np.asarray(rows, dtype=float).reshape(-1,4)
