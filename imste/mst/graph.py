"""Iterated minimum spanning forests over a supplied sparse distance graph."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components

from ._kruskal import _extract_ranked_msts


def iterated_graph_edges(
    distance_graph: sparse.spmatrix,
    n_msts: int,
    progress_callback: Callable[[int, int, str], None] | None = None,
    *,
    return_ranks: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Build ranked spanning forests using only explicitly stored graph edges.

    Distances determine edge ordering. Each iteration first consumes unused
    edges in distance order, then reuses the shortest previously used edges
    needed to connect each original graph component. Reuse increments the
    edge rank, matching the penalty used by the feature-based IMSTE builders.

    Directed entries are treated as undirected candidates. If both directions
    exist, the smaller stored distance is used. Explicitly stored zero
    distances are retained; implicit sparse zeros are absent edges.

    Parameters
    ----------
    distance_graph : scipy.sparse.spmatrix
        Square sparse distance graph. Stored values must be finite and
        non-negative; diagonal entries are ignored.
    n_msts : int
        Number of spanning-forest iterations to build.
    progress_callback : callable or None
        Optional callback receiving ``(completed, total, detail)`` per forest.
    return_ranks : bool
        If true, return integer edge ranks. Otherwise return inverse-rank edge
        weights as the second array.

    Returns
    -------
    edges : ndarray of shape (n_edges, 2)
        Selected undirected edges, grouped by forest iteration.
    ranks_or_weights : ndarray of shape (n_edges,)
        Integer reuse ranks or their inverse weights, as selected by
        ``return_ranks``.
    """
    if not sparse.issparse(distance_graph):
        raise ValueError("distance_graph must be a SciPy sparse matrix.")
    graph = distance_graph.tocoo(copy=True)
    if graph.ndim != 2 or graph.shape[0] != graph.shape[1]:
        raise ValueError("distance_graph must be square.")
    if graph.shape[0] < 2:
        raise ValueError("distance_graph must contain at least two samples.")
    n_msts = int(n_msts)
    if n_msts < 1:
        raise ValueError("n_msts must be at least 1.")

    values = np.asarray(graph.data, dtype=np.float64)
    if not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError("Stored distance_graph edge values must be finite and non-negative.")

    # Collapse duplicate and reciprocal entries into one undirected edge with
    # the minimum observed distance. Ignore self loops for tree construction.
    n_samples = graph.shape[0]
    keep = graph.row != graph.col
    if not keep.any():
        raise ValueError("distance_graph must contain at least one off-diagonal edge.")
    left = np.minimum(graph.row, graph.col)[keep].astype(np.intp, copy=False)
    right = np.maximum(graph.row, graph.col)[keep].astype(np.intp, copy=False)
    costs = values[keep]
    by_pair = np.lexsort((costs, right, left))
    left, right = left[by_pair], right[by_pair]
    first = np.r_[True, (left[1:] != left[:-1]) | (right[1:] != right[:-1])]
    left, right, costs = left[first], right[first], costs[by_pair[first]]
    # Stable distance sort retains endpoint order for ties.
    order = np.argsort(costs, kind="stable")
    topology = sparse.csr_matrix(
        (np.ones(left.size, dtype=np.uint8), (left, right)),
        shape=(n_samples, n_samples),
    )
    n_components = connected_components(topology, directed=False, return_labels=False)
    edge_array, rank_array, completed = _extract_ranked_msts(
        left, right, order, n_samples, n_msts, n_components, progress_callback
    )
    if completed != n_msts:
        raise ValueError("Could not construct a spanning forest from distance_graph.")
    if return_ranks:
        return edge_array, rank_array
    return edge_array, 1.0 / rank_array.astype(np.float64)
