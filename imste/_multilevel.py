"""Rank-only graph coarsening and coarse-to-fine coordinate expansion."""

from __future__ import annotations

import numpy as np
from numba import njit
from scipy.sparse import csr_matrix, issparse
from scipy.sparse.csgraph import connected_components


def _canonical_edges(
    edges: np.ndarray, weights: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    edges = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
    weights = np.asarray(weights, dtype=np.float64).reshape(-1)
    if edges.shape[0] != weights.size:
        raise ValueError("edges and weights must contain the same number of entries.")
    if not np.isfinite(weights).all() or np.any(weights <= 0):
        raise ValueError("edge weights must be finite and positive.")
    if not edges.size:
        return edges, weights
    edges = np.sort(edges, axis=1)
    order = np.lexsort((edges[:, 1], edges[:, 0]))
    edges, weights = edges[order], weights[order]
    starts = np.r_[True, np.any(edges[1:] != edges[:-1], axis=1)]
    positions = np.flatnonzero(starts)
    return edges[positions], np.add.reduceat(weights, positions)


def select_seeds(
    n_nodes: int, edges: np.ndarray, weights: np.ndarray, target: int
) -> np.ndarray:
    """Select deterministic high weighted-degree seeds, preferring an independent set."""
    edges, weights = _canonical_edges(edges, weights)
    graph, order = _ordered_graph(n_nodes, edges, weights)
    return _select_seeds(graph.indptr, graph.indices, order, target)


def _ordered_graph(n_nodes, edges, weights):
    rows = np.r_[edges[:, 0], edges[:, 1]]
    cols = np.r_[edges[:, 1], edges[:, 0]]
    values = np.tile(weights, 2)
    graph = csr_matrix((values, (rows, cols)), shape=(n_nodes, n_nodes))
    degree = np.bincount(rows, weights=values, minlength=n_nodes)
    return graph, np.argsort(-degree, kind="stable")


@njit(cache=True)
def _select_seeds(indptr, indices, order, target):
    selected = np.empty(min(target, len(order)), dtype=np.int64)
    taken = np.zeros(len(order), dtype=np.bool_)
    count = 0
    for independent in (True, False):
        for node in order:
            if count == len(selected):
                return selected
            if taken[node]:
                continue
            if independent and _any_taken(indptr, indices, taken, node):
                continue
            taken[node] = True
            selected[count] = node
            count += 1
    return selected


@njit(cache=True)
def _any_taken(indptr, indices, taken, node):
    for i in range(indptr[node], indptr[node + 1]):
        if taken[indices[i]]:
            return True
    return False


@njit(cache=True)
def _propagate_round(indptr, indices, weights, labels, votes, touched):
    # Read only the previous round, preserving synchronous propagation.
    result = labels.copy()
    changed = 0
    for node in range(len(labels)):
        if labels[node] >= 0:
            continue
        count = 0
        for i in range(indptr[node], indptr[node + 1]):
            label = labels[indices[i]]
            if label >= 0:
                if votes[label] == 0:
                    touched[count] = label
                    count += 1
                votes[label] += weights[i]
        best_weight = 0.0
        for i in range(count):
            label = touched[i]
            weight = votes[label]
            if weight > best_weight or (weight == best_weight and label < result[node]):
                result[node] = label
                best_weight = weight
            votes[label] = 0.0
        if count:
            changed += 1
    return result, changed


def propagate_labels(
    n_nodes: int,
    edges: np.ndarray,
    weights: np.ndarray,
    seeds: np.ndarray,
    *,
    progress_callback=None,
) -> np.ndarray:
    """Synchronously assign nodes to neighboring seed labels with deterministic ties."""
    edges, weights = _canonical_edges(edges, weights)
    graph, _ = _ordered_graph(n_nodes, edges, weights)
    return _propagate(graph, seeds, progress_callback)


def _propagate(graph, seeds, progress_callback):
    n_nodes = graph.shape[0]
    seeds = np.asarray(seeds, dtype=np.int64)
    labels = np.full(n_nodes, -1, dtype=np.int64)
    labels[seeds] = np.arange(len(seeds), dtype=np.int64)
    assigned = int(np.count_nonzero(labels >= 0))
    votes = np.zeros(len(seeds), dtype=np.float64)
    touched = np.empty(len(seeds), dtype=np.int64)
    if progress_callback is not None:
        progress_callback(assigned, n_nodes, "Label propagation")
    while graph.nnz and assigned < n_nodes:
        labels, changed = _propagate_round(
            graph.indptr, graph.indices, graph.data, labels, votes, touched
        )
        assigned += changed
        if progress_callback is not None:
            progress_callback(assigned, n_nodes, "Label propagation")
        if not changed:
            raise ValueError("Every connected component must contain a seed.")
    return labels


def coarsen_graph(
    n_nodes: int,
    edges: np.ndarray,
    weights: np.ndarray,
    reduction_ratio: int,
    *,
    progress_callback=None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return fine-node labels and the weighted quotient graph."""
    edges, weights = _canonical_edges(edges, weights)
    return _coarsen_canonical(
        n_nodes, edges, weights, reduction_ratio, progress_callback
    )


def _coarsen_canonical(n_nodes, edges, weights, reduction_ratio, progress_callback):
    if n_nodes <= 1:
        return np.arange(n_nodes), np.empty((0, 2), dtype=np.int64), np.empty(0)
    adjacency, order = _ordered_graph(n_nodes, edges, weights)
    n_components, components = connected_components(adjacency, directed=False)
    target = max(n_components, int(np.ceil(n_nodes / reduction_ratio)))
    seeds = _select_seeds(adjacency.indptr, adjacency.indices, order, target)
    # The first ordered node in each missing component has highest degree.
    seeded = np.zeros(n_components, dtype=bool)
    seeded[components[seeds]] = True
    if not seeded.all():
        _, first = np.unique(components[order], return_index=True)
        seeds = np.r_[seeds, order[first[~seeded]]]
    labels = _propagate(adjacency, np.sort(seeds), progress_callback)
    # Label ids follow sorted seeds, so all ties are stable across runs.
    if edges.size:
        left, right = labels[edges[:, 0]], labels[edges[:, 1]]
        crossing = left != right
        quotient_edges, quotient_weights = _canonical_edges(
            np.column_stack((left[crossing], right[crossing])), weights[crossing]
        )
    else:
        quotient_edges = np.empty((0, 2), dtype=np.int64)
        quotient_weights = np.empty(0, dtype=np.float64)
    return labels, quotient_edges, quotient_weights


def build_multilevel_hierarchy(
    n_nodes: int,
    edges: np.ndarray,
    ranks: np.ndarray,
    *,
    base_weights: np.ndarray | None = None,
    reduction_ratio: int = 4,
    base_size: int = 1024,
    n_levels: int | None = None,
    progress_callback=None,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Build successive levels, each mapping previous nodes to its quotient."""
    initial_weights = (
        1.0 / np.asarray(ranks, dtype=np.float64)
        if base_weights is None
        else np.asarray(base_weights, dtype=np.float64)
    )
    if initial_weights.shape != (len(edges),):
        raise ValueError("base_weights must contain one value per edge.")
    current_edges, current_weights = _canonical_edges(edges, initial_weights)
    current_nodes = n_nodes
    levels = []
    while current_nodes > 1 and (
        current_nodes > base_size if n_levels is None else len(levels) < n_levels
    ):
        level_number = len(levels) + 1

        def report_level_progress(completed, total, _stage):
            if progress_callback is not None:
                progress_callback(
                    completed,
                    total,
                    f"Coarsening level {level_number} ({current_nodes:,} nodes)",
                )

        if progress_callback is not None:
            progress_callback(
                0,
                current_nodes,
                f"Coarsening level {level_number} ({current_nodes:,} nodes)",
            )
        labels, next_edges, next_weights = _coarsen_canonical(
            current_nodes,
            current_edges,
            current_weights,
            reduction_ratio,
            progress_callback=report_level_progress,
        )
        next_nodes = int(labels.max()) + 1 if labels.size else 0
        # In explicit-depth mode, a one-node quotient has no layout to preserve.
        if next_nodes >= current_nodes or (n_levels is not None and next_nodes < 2):
            break
        levels.append((labels, current_edges, current_weights))
        current_nodes, current_edges, current_weights = (
            next_nodes,
            next_edges,
            next_weights,
        )
    return levels


def aggregate_features_by_group(features, labels: np.ndarray):
    """Return the per-group mean feature vector without densifying sparse input."""
    labels = np.asarray(labels, dtype=np.int64)
    n_groups = int(labels.max()) + 1 if labels.size else 0
    counts = np.bincount(labels, minlength=n_groups).astype(np.float64)
    membership = csr_matrix(
        (np.ones(labels.size, dtype=np.float64), (labels, np.arange(labels.size))),
        shape=(n_groups, labels.size),
    )
    if issparse(features):
        grouped = membership @ csr_matrix(features)
        return grouped.multiply(1.0 / counts[:, None]).tocsr()
    grouped = np.asarray(membership @ np.asarray(features))
    return grouped / counts[:, None]


def expand_coordinates(
    labels: np.ndarray,
    edges: np.ndarray,
    weights: np.ndarray,
    coarse_coordinates: np.ndarray,
    *,
    random_state: int | None = 42,
) -> np.ndarray:
    """Expand group coordinates by weighted neighbor averages plus seeded jitter."""
    labels = np.asarray(labels, dtype=np.int64)
    coarse = np.asarray(coarse_coordinates, dtype=np.float64)
    n_components = coarse.shape[1]
    expanded = coarse[labels]
    sums = np.zeros_like(expanded)
    totals = np.zeros(labels.size, dtype=np.float64)
    edges = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
    weights = np.asarray(weights, dtype=np.float64).reshape(-1)
    if len(edges) != len(weights):
        raise ValueError("edges and weights must contain the same number of entries.")
    _accumulate_neighbors(labels, edges, weights, coarse, sums, totals)
    has_neighbors = totals > 0
    expanded[has_neighbors] = sums[has_neighbors] / totals[has_neighbors, None]
    if np.any(~has_neighbors):
        scale = float(np.sqrt(np.mean(np.var(coarse, axis=0)))) if coarse.size else 0.0
        jitter_scale = max(scale * 1e-3, 1e-6)
        rng = np.random.RandomState(random_state)
        expanded[~has_neighbors] += rng.normal(
            scale=jitter_scale, size=(np.count_nonzero(~has_neighbors), n_components)
        )
    return expanded.astype(np.float32)


@njit(cache=True)
def _accumulate_neighbors(labels, edges, weights, coarse, sums, totals):
    for i in range(len(edges)):
        left, right = edges[i]
        gl, gr = labels[left], labels[right]
        if gl == gr:
            continue
        weight = weights[i]
        for j in range(coarse.shape[1]):
            sums[left, j] += weight * coarse[gr, j]
            sums[right, j] += weight * coarse[gl, j]
        totals[left] += weight
        totals[right] += weight
