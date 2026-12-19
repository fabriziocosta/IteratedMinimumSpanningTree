"""Label-free bridges between size-balanced cuts of a density-parent tree."""
from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.spatial import cKDTree
from sklearn.neighbors import NearestNeighbors

from ._neighbor_repair import feature_neighbors


def _density_parents(X, random_state):
    n = len(X)
    neighbors = feature_neighbors(X, min(32, n - 1), "euclidean", random_state)
    density = np.empty(n, dtype=float)
    span = float(np.ptp(X, axis=0).max())
    floor = max(span * 1e-12, np.finfo(float).eps)
    batch = min(1024, max(1, 1_000_000 // (neighbors.shape[1] * X.shape[1])))
    for lo in range(0, n, batch):
        hi = min(lo + batch, n)
        distances = np.linalg.norm(X[neighbors[lo:hi]] - X[lo:hi, None], axis=2)
        density[lo:hi] = (1 / np.maximum(distances, floor)).sum(axis=1)
    order = np.lexsort((np.arange(n), -density))
    rank = np.argsort(order)
    earlier = rank[neighbors] < rank[:, None]
    rows = np.flatnonzero(earlier.any(axis=1))
    parent = np.full(n, -1, dtype=np.intp)
    parent[rows] = neighbors[rows, earlier[rows].argmax(axis=1)]

    # Neighbourhood maxima still need a parent. Reuse disjoint KD-tree
    # searches over earlier density ranks rather than constructing all pairs.
    best = np.full(n, np.inf)

    def link(lo, hi, queries):
        if hi - lo <= 1 or not queries.size:
            return
        mid = (lo + hi) // 2
        split = np.searchsorted(queries, mid)
        right = queries[split:]
        if right.size:
            q = order[right]
            donors = order[lo:mid]
            d, j = cKDTree(X[donors]).query(X[q], eps=.05)
            better = (d < best[q]) | ((d == best[q]) & (donors[j] < parent[q]))
            parent[q[better]] = donors[j[better]]
            best[q[better]] = d[better]
        link(lo, mid, queries[:split])
        link(mid, hi, right)

    link(0, n, np.flatnonzero(parent[order] < 0)[1:])
    return parent


def _balanced_tree_labels(parent, count):
    """Prefer connected subtree cuts; split DFS order when balance requires it."""
    n = len(parent)
    children = [[] for _ in parent]
    for child, p in enumerate(parent):
        if p >= 0:
            children[p].append(child)
    root = int(np.flatnonzero(parent < 0)[0])
    order = []
    stack = [root]
    stop = np.ones(n, dtype=np.intp)
    while stack:
        node = stack.pop()
        order.append(node)
        stack.extend(reversed(children[node]))
    for node in reversed(order[1:]):
        stop[parent[node]] += stop[node]
    order = np.asarray(order)
    ends = np.arange(n) + stop[order]
    labels = np.empty(n, dtype=np.intp)
    minimum = max(1, int(np.floor(.75 * n / count)))
    maximum = int(np.ceil(1.25 * n / count))

    def split(rows, groups, first):
        if groups == 1:
            labels[order[rows]] = first
            return
        left = groups // 2
        right = groups - left
        target = round(len(rows) * left / groups)
        floor = max(left * minimum, len(rows) - right * maximum)
        ceiling = min(left * maximum, len(rows) - right * minimum)
        ends_inside = np.searchsorted(rows, ends[rows])
        size = ends_inside - np.arange(len(rows))
        eligible = ((size >= floor) & (size <= ceiling) & (size < len(rows))
                    & (size > 0))
        if np.any(eligible):
            start = int(np.argmin(np.where(eligible, abs(size - target), np.inf)))
            end = ends_inside[start]
            a, z = rows[start:end], np.r_[rows[:start], rows[end:]]
        else:
            # No single edge can partition a star-like branch evenly.
            i = int(np.clip(target, floor, ceiling))
            a, z = rows[:i], rows[i:]
        split(a, left, first)
        split(z, right, first + left)

    split(np.arange(n), count, 0)
    return labels


def _edge_keys(edges, n):
    return edges.min(axis=1) * np.int64(n) + edges.max(axis=1)


def _bridge_candidates(X, labels, blocked, k):
    n = len(X)
    keys, weights = [], []
    for group in np.unique(labels):
        pool = np.flatnonzero(labels == group)
        queries = np.flatnonzero(labels != group)
        model = NearestNeighbors(n_neighbors=min(k, len(pool)), algorithm="brute", n_jobs=1)
        model.fit(X[pool])
        for lo in range(0, len(queries), 4096):
            rows = queries[lo:lo + 4096]
            d, ind = model.kneighbors(X[rows])
            a, z = rows[:, None], pool[ind]
            keys.append((np.minimum(a,z)*np.int64(n) + np.maximum(a,z)).ravel())
            weights.append(d.astype(np.float32).ravel())
    keys, weights = np.concatenate(keys), np.concatenate(weights)
    order = np.argsort(keys, kind="stable")
    keys, weights = keys[order], weights[order]
    first = np.r_[0, np.flatnonzero(np.diff(keys)) + 1]
    keys, weights = keys[first], np.minimum.reduceat(weights,first)
    keep = ~np.isin(keys, blocked)
    return keys[keep], np.maximum(weights[keep], np.finfo(np.float32).tiny)


def _distinct_trees(n, keys, weights, count):
    a, z = np.divmod(keys, n)
    eligible = np.ones(len(keys), dtype=bool)
    parts = []
    for _ in range(count):
        graph = csr_matrix((weights[eligible], (a[eligible], z[eligible])), shape=(n,n))
        mst = minimum_spanning_tree(graph).tocoo()
        if mst.nnz != n - 1:
            return None
        edges = np.column_stack((mst.row, mst.col))
        parts.append(edges)
        eligible[np.searchsorted(keys, _edge_keys(edges,n))] = False
    return np.concatenate(parts)


def build_cluster_bridges(X, base_edges, n_clusters, n_msts, random_state, progress=None):
    n = len(X)
    if not 2 <= n_clusters <= n:
        raise ValueError("use_n_clusters must be between 2 and the number of input rows.")
    if progress:
        progress(0, 2, "Estimating feature density and cutting the tree")
    labels = _balanced_tree_labels(_density_parents(X, random_state), n_clusters)
    if progress:
        progress(1, 2, "Building cross-cluster spanning trees")
    blocked = np.unique(_edge_keys(base_edges, n))
    sizes = np.bincount(labels)
    available = (n*n - int(sizes @ sizes)) // 2
    a,z = np.divmod(blocked,n)
    if available - np.count_nonzero(labels[a] != labels[z]) < n_msts * (n - 1):
        raise ValueError("Not enough distinct cross-cluster edges; use fewer MSTs or more clusters.")
    for k in dict.fromkeys((min(8,len(X)), min(16,len(X)), min(32,len(X)))):
        keys, weights = _bridge_candidates(X, labels, blocked, k)
        extra = _distinct_trees(n, keys, weights, n_msts)
        if extra is not None:
            if progress:
                progress(2, 2, "Cross-cluster trees ready")
            return extra, labels
    raise ValueError("The sparse cross-cluster graph could not supply all bridge trees; use fewer MSTs or change the cluster count.")
