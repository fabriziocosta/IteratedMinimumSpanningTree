"""Shared ranked spanning forest extraction over ordered undirected edges."""

import numpy as np
from numba import njit


@njit(cache=True)
def _find_root(parent: np.ndarray, item: int) -> int:
    root = item
    while parent[root] != root:
        root = parent[root]
    while parent[item] != item:
        next_item = parent[item]
        parent[item] = root
        item = next_item
    return root


@njit(cache=True)
def _union_roots(parent: np.ndarray, sizes: np.ndarray, left: int, right: int) -> bool:
    left_root = _find_root(parent, left)
    right_root = _find_root(parent, right)
    if left_root == right_root:
        return False
    if sizes[left_root] < sizes[right_root]:
        left_root, right_root = right_root, left_root
    parent[right_root] = left_root
    sizes[left_root] += sizes[right_root]
    return True


@njit(cache=True)
def _extract_forest(
    src,
    dst,
    order,
    n_samples,
    required,
    rank,
    edge_last_rank,
    result_edges,
    result_ranks,
    output,
):
    parent = np.arange(n_samples, dtype=np.int64)
    sizes = np.ones(n_samples, dtype=np.int64)
    count = 0
    for order_position in range(len(order)):
        edge_index = order[order_position]
        if edge_last_rank[edge_index] != 0:
            continue
        left = src[edge_index]
        right = dst[edge_index]
        if _union_roots(parent, sizes, left, right):
            result_edges[output, 0] = left
            result_edges[output, 1] = right
            result_ranks[output] = rank
            edge_last_rank[edge_index] = rank
            output += 1
            count += 1
            if count == required:
                break
    if count != required:
        # Preserve the requested tree count when a sparse candidate graph
        # has a local edge bottleneck. Reuse only edges needed to connect
        # the residual forest, incrementing that edge's rank each time so
        # repeated use is progressively penalized.
        for order_position in range(len(order)):
            edge_index = order[order_position]
            if edge_last_rank[edge_index] == 0:
                continue
            left = src[edge_index]
            right = dst[edge_index]
            if _union_roots(parent, sizes, left, right):
                result_edges[output, 0] = left
                result_edges[output, 1] = right
                edge_last_rank[edge_index] += 1
                result_ranks[output] = edge_last_rank[edge_index]
                output += 1
                count += 1
                if count == required:
                    break
    return output, count


def _extract_ranked_msts(
    src: np.ndarray,
    dst: np.ndarray,
    order: np.ndarray,
    n_samples: int,
    n_msts: int,
    n_components: int = 1,
    progress_callback=None,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Keep callbacks between compiled passes and allow partial FAMST results."""
    required = n_samples - n_components
    edge_last_rank = np.zeros(len(src), dtype=np.int32)
    result_edges = np.empty((n_msts * required, 2), dtype=np.int64)
    result_ranks = np.empty(n_msts * required, dtype=np.int32)
    output = 0
    for rank in range(1, n_msts + 1):
        output, count = _extract_forest(
            src,
            dst,
            order,
            n_samples,
            required,
            rank,
            edge_last_rank,
            result_edges,
            result_ranks,
            output,
        )
        if count != required:
            return result_edges[:output], result_ranks[:output], rank - 1
        if progress_callback is not None:
            progress_callback(rank, n_msts, f"Graph forest ({n_components} components)")
    return result_edges, result_ranks, n_msts
