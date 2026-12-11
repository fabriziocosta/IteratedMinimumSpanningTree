"""Exact Prim construction for iterated spanning trees."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy.spatial.distance import cdist
from scipy.sparse import csr_matrix, issparse
from sklearn.metrics import pairwise_distances
from sklearn.metrics.pairwise import euclidean_distances


def _cosine_safe_normalize(X: object) -> np.ndarray | csr_matrix:
    """Normalize rows without squaring their original, possibly huge, values."""
    if issparse(X):
        source = csr_matrix(X, dtype=np.float64, copy=False)
        if source.data.size == 0 or np.max(np.abs(source.data)) <= 1.0:
            row_norms = np.fromiter(
                (
                    np.linalg.norm(source.data[source.indptr[row]:source.indptr[row + 1]])
                    for row in range(source.shape[0])
                ),
                dtype=np.float64,
                count=source.shape[0],
            )
            if np.allclose(row_norms, 1.0, rtol=1e-12, atol=1e-12):
                return source
        result = source.copy()
        for row in range(result.shape[0]):
            start, stop = result.indptr[row : row + 2]
            values = result.data[start:stop]
            if values.size == 0:
                continue
            scale = float(np.max(np.abs(values)))
            if scale == 0.0:
                continue
            values /= scale
            norm = float(np.linalg.norm(values))
            if norm > 0.0:
                values /= norm
        return result

    source = np.asarray(X, dtype=np.float64)
    if source.size == 0:
        return source
    if np.max(np.abs(source)) <= 1.0:
        norms = np.linalg.norm(source, axis=1, keepdims=True)
        if np.allclose(norms, 1.0, rtol=1e-12, atol=1e-12):
            return source
    result = source
    scales = np.max(np.abs(result), axis=1, keepdims=True)
    safe_scales = np.where(scales > 0.0, scales, 1.0)
    result = result / safe_scales
    norms = np.linalg.norm(result, axis=1, keepdims=True)
    safe_norms = np.where(norms > 0.0, norms, 1.0)
    return result / safe_norms


# Bound retained dense distance storage. Larger fits recompute rows per tree.
_PRIM_DISTANCE_BYTES = 256 * 1024**2


def iterated_prim_edges(
    X: object,
    n_msts: int,
    progress_callback: Callable[[int, int, str], None] | None = None,
    *,
    return_ranks: bool = False,
    metric: str = "euclidean",
) -> tuple[np.ndarray, np.ndarray]:
    """Return exact trees using dense Prim, reusing bottleneck edges as needed.

    CSR and large dense inputs compute one row at a time. Small dense
    inputs retain distances across trees.
    """
    if issparse(X) or len(X) ** 2 * 8 > _PRIM_DISTANCE_BYTES:
        return _iterated_row_prim_edges(
            csr_matrix(X) if issparse(X) else np.asarray(X),
            n_msts,
            progress_callback,
            return_ranks=return_ranks,
            metric=metric,
        )
    if metric == "cosine":
        X = _cosine_safe_normalize(X)
        nonzero_rows = np.flatnonzero(np.any(X != 0.0, axis=1))
        distances = np.ones((len(X), len(X)), dtype=np.float64)
        if nonzero_rows.size:
            nonzero_distances = cdist(
                X[nonzero_rows], X[nonzero_rows], metric="cosine"
            )
            distances[np.ix_(nonzero_rows, nonzero_rows)] = nonzero_distances
    elif metric == "euclidean":
        distances = cdist(X, X, metric="euclidean")
    else:
        distances = pairwise_distances(X, metric=metric)
    if not np.isfinite(distances).all():
        raise ValueError("Pairwise distances overflowed; rescale X before fitting.")
    np.fill_diagonal(distances, 0.0)
    return iterated_prim_distance_edges(
        distances, n_msts, progress_callback=progress_callback,
        return_ranks=return_ranks,
    )


def _iterated_row_prim_edges(
    X,
    n_msts: int,
    progress_callback: Callable[[int, int, str], None] | None = None,
    *,
    return_ranks: bool = False,
    metric: str = "euclidean",
) -> tuple[np.ndarray, np.ndarray]:
    """Exact Prim over individual rows without forming an all-pairs matrix."""
    n_samples = X.shape[0]
    if metric == "cosine":
        X = _cosine_safe_normalize(X)
    used_neighbors: list[set[int]] = [set() for _ in range(n_samples)]
    edge_last_rank: dict[tuple[int, int], int] = {}
    edges: list[tuple[int, int]] = []
    weights: list[float] = []
    ranks: list[int] = []

    def distances_from(sample: int) -> np.ndarray:
        if not issparse(X):
            row = X[sample : sample + 1]
            if metric in ("cosine", "euclidean"):
                values = cdist(row, X, metric=metric).ravel()
                if metric == "cosine":
                    # Match the retained matrix for zero vectors.
                    values[np.isnan(values)] = 1.0
            else:
                values = pairwise_distances(row, X, metric=metric).ravel()
        elif metric == "euclidean":
            values = euclidean_distances(X[sample], X, squared=True).ravel()
        elif metric == "cosine":
            similarities = (X[sample] @ X.T).toarray().ravel()
            values = np.clip(1.0 - similarities, 0.0, 2.0)
        else:
            values = pairwise_distances(X[sample], X, metric=metric).ravel()
        if not np.isfinite(values).all():
            raise ValueError("Pairwise distances overflowed; rescale X before fitting.")
        return values

    for rank in range(1, n_msts + 1):
        in_tree = np.zeros(n_samples, dtype=bool)
        best = np.full(n_samples, np.inf, dtype=np.float64)
        parent = np.full(n_samples, -1, dtype=np.intp)
        parent_reused = np.zeros(n_samples, dtype=bool)
        best[0] = 0.0

        for _ in range(n_samples):
            candidates = np.where(in_tree, np.inf, best)
            node = int(np.argmin(candidates))
            if not np.isfinite(candidates[node]):
                remaining = np.flatnonzero(~in_tree)
                best_distance = np.inf
                best_left = -1
                best_right = -1
                for left in np.flatnonzero(in_tree):
                    distances = distances_from(int(left))[remaining]
                    offset = int(np.argmin(distances))
                    distance = float(distances[offset])
                    if distance < best_distance:
                        best_distance = distance
                        best_left = int(left)
                        best_right = int(remaining[offset])
                if best_left < 0 or best_right < 0:
                    raise ValueError(f"Could not connect all samples in tree {rank}.")
                node = best_right
                best[node] = best_distance
                parent[node] = best_left
                parent_reused[node] = True

            in_tree[node] = True
            if parent[node] != -1:
                other = int(parent[node])
                edge = (min(other, node), max(other, node))
                edge_rank = edge_last_rank[edge] + 1 if parent_reused[node] else rank
                edge_last_rank[edge] = edge_rank
                edges.append((other, node))
                weights.append(1.0 / edge_rank)
                ranks.append(edge_rank)
                used_neighbors[other].add(node)
                used_neighbors[node].add(other)

            remaining = ~in_tree
            connectable = remaining.copy()
            if used_neighbors[node]:
                connectable[np.fromiter(used_neighbors[node], dtype=np.intp)] = False
            distances = distances_from(node)
            improve = connectable & (distances <= best)
            best[improve] = distances[improve]
            parent[improve] = node
            parent_reused[improve] = False

        if progress_callback is not None:
            progress_callback(rank, n_msts, "Prim")

    edge_array = np.asarray(edges, dtype=np.intp).reshape(-1, 2)
    rank_array = np.asarray(ranks, dtype=np.int32)
    if return_ranks:
        return edge_array, rank_array
    return edge_array, np.asarray(weights, dtype=np.float64)


def iterated_prim_distance_edges(
    distances: np.ndarray,
    n_msts: int,
    progress_callback: Callable[[int, int, str], None] | None = None,
    *,
    return_ranks: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Construct ranked trees, penalizing an edge each time it is reused."""
    n_samples = distances.shape[0]

    # A packed bit matrix stores which edges remain available after earlier
    # trees are removed. This also preserves legitimate zero-distance edges.
    available = np.full(
        (n_samples, (n_samples + 7) // 8), 0xFF, dtype=np.uint8
    )
    sample_ids = np.arange(n_samples)
    available[sample_ids, sample_ids >> 3] &= np.bitwise_not(
        (1 << (sample_ids & 7)).astype(np.uint8)
    )
    edges: list[tuple[int, int]] = []
    weights: list[float] = []
    ranks: list[int] = []
    edge_last_rank: dict[tuple[int, int], int] = {}

    for rank in range(1, n_msts + 1):
        in_tree = np.zeros(n_samples, dtype=bool)
        best = np.full(n_samples, np.inf, dtype=np.float64)
        parent = np.full(n_samples, -1, dtype=np.intp)
        parent_reused = np.zeros(n_samples, dtype=bool)
        best[0] = 0.0

        for _ in range(n_samples):
            candidates = np.where(in_tree, np.inf, best)
            node = int(np.argmin(candidates))
            if not np.isfinite(candidates[node]):
                # The unused graph cannot cross this cut. Reuse its shortest
                # complete-graph edge and increment that edge's penalty rank.
                remaining = np.flatnonzero(~in_tree)
                best_distance = np.inf
                best_left = -1
                best_right = -1
                for left in np.flatnonzero(in_tree):
                    distances_to_remaining = distances[left, remaining]
                    offset = int(np.argmin(distances_to_remaining))
                    distance = float(distances_to_remaining[offset])
                    if distance < best_distance:
                        best_distance = distance
                        best_left = int(left)
                        best_right = int(remaining[offset])
                if best_left < 0 or best_right < 0:
                    raise ValueError(f"Could not connect all samples in tree {rank}.")
                node = best_right
                best[node] = best_distance
                parent[node] = best_left
                parent_reused[node] = True

            in_tree[node] = True
            if parent[node] != -1:
                other = int(parent[node])
                edge = (min(other, node), max(other, node))
                if parent_reused[node]:
                    edge_rank = edge_last_rank[edge] + 1
                else:
                    edge_rank = rank
                edge_last_rank[edge] = edge_rank
                edges.append((other, node))
                weights.append(1.0 / edge_rank)
                ranks.append(edge_rank)
                available[other, node >> 3] &= np.uint8(
                    0xFF ^ (1 << (node & 7))
                )
                available[node, other >> 3] &= np.uint8(
                    0xFF ^ (1 << (other & 7))
                )

            remaining = ~in_tree
            available_row = np.unpackbits(
                available[node], bitorder="little", count=n_samples
            ).astype(bool)
            connectable = remaining & available_row
            improve = connectable & (distances[node] <= best)
            best[improve] = distances[node, improve]
            parent[improve] = node
            parent_reused[improve] = False
        if progress_callback is not None:
            progress_callback(rank, n_msts, "Prim")

    edge_array = np.asarray(edges, dtype=np.intp).reshape(-1, 2)
    rank_array = np.asarray(ranks, dtype=np.int32)
    if return_ranks:
        return edge_array, rank_array
    return edge_array, np.asarray(weights, dtype=np.float64)
