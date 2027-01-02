"""Numba kernels for deterministic rank-scheduled IMSTE SGD."""

from __future__ import annotations

from collections.abc import Callable
from time import perf_counter

import numpy as np
from numba import njit


def rank_phases(tree_ranks: np.ndarray, random_state: int | None) -> np.ndarray:
    """Choose one reproducible epoch phase per tree rank."""
    n_ranks = int(np.max(tree_ranks)) if tree_ranks.size else 0
    phases = np.zeros(n_ranks + 1, dtype=np.int64)
    rng = np.random.RandomState(random_state)
    for rank in range(2, n_ranks + 1):
        phases[rank] = rng.randint(rank)
    return phases


def active_edges_for_epoch(
    tree_ranks: np.ndarray, epoch: int, phases: np.ndarray
) -> np.ndarray:
    """Return scheduled edge indices; exposed for exact scheduler tests."""
    if not tree_ranks.size:
        return np.empty(0, dtype=np.intp)
    return np.flatnonzero(epoch % tree_ranks == phases[tree_ranks])


def expected_active_edge_count(tree_ranks: np.ndarray) -> float:
    """Expected active edge count, used for the normalized rank-weighted mean."""
    return float(np.sum(1.0 / tree_ranks)) if tree_ranks.size else 1.0


def _make_rank_sampler(rank_counts, budget, schedule_by_rank, random_state):
    """Return a reproducible scheduler shared by the CPU and GPU optimizers."""
    if budget is None:
        empty = np.empty(0, dtype=np.bool_)
        return lambda: empty
    if not schedule_by_rank:
        raise ValueError("MST sampling requires rank scheduling.")
    if (
        isinstance(budget, (bool, np.bool_))
        or not isinstance(budget, (int, np.integer))
        or budget < 1
    ):
        raise ValueError("sampled_msts_per_epoch must be a positive integer.")
    secondary = np.flatnonzero(rank_counts[2:]) + 2
    weights = 1.0 / secondary
    if len(weights):
        weights /= weights.sum()
    take = min(budget - 1, len(secondary))
    selected = np.zeros(len(rank_counts), dtype=np.bool_)
    sampler = np.random.RandomState(random_state)

    def draw():
        selected.fill(False)
        if len(selected) > 1:
            selected[1] = True
        if take:
            selected[sampler.choice(secondary, size=take, replace=False, p=weights)] = True
        return selected

    return draw


def _make_edge_plan(grouped, offsets, n_epochs, budget, seed):
    """Prebuild rank-balanced quotas and reusable, shuffled edge rings."""
    rng = np.random.RandomState(seed)
    pools = grouped.copy()
    counts = np.diff(offsets)[1:]
    budget = min(budget, int(counts.sum()))
    targets = np.zeros(len(counts), dtype=np.float64)
    ranks = np.arange(2, len(counts) + 2)
    remaining = budget
    pending = counts > 0
    while remaining and pending.any():
        w = counts[pending] / ranks[pending]
        q = (remaining * w) / w.sum()
        capped = q >= counts[pending]
        ix = np.flatnonzero(pending)
        if not capped.any():
            targets[ix] = q
            break
        ix = ix[capped]
        targets[ix] = counts[ix]
        remaining -= int(counts[ix].sum())
        pending[ix] = False
    cdf = np.r_[0.0, np.cumsum(targets)]
    cdf[-1] = budget
    phase = rng.random_sample((n_epochs, 1))
    quotas = np.diff(np.floor(cdf[None, :] + phase), axis=1).astype(np.int32)
    for rank in range(2, len(offsets)):
        rng.shuffle(pools[offsets[rank - 1]:offsets[rank]])
    return pools, quotas, np.zeros(len(offsets), dtype=np.int64), budget


@njit(cache=True)
def _active_edges_for_edge_plan(pools, offsets, quotas, offsets_in_ring, seed, buffer):
    cursor = offsets[1]
    buffer[:cursor] = pools[:cursor]
    for i in range(len(quotas)):
        take = quotas[i]
        if take == 0:
            continue
        rank = i + 2
        start, end = offsets[rank - 1], offsets[rank]
        begin = offsets_in_ring[rank]
        first = min(take, end - start - begin)
        buffer[cursor:cursor + first] = pools[start + begin:start + begin + first]
        buffer[cursor + first:cursor + take] = pools[start:start + take - first]
        cursor += take
        offsets_in_ring[rank] = (begin + take) % (end - start)
    active = buffer[:cursor]
    _shuffle_active(active, seed)
    return active


@njit(cache=True)
def _attraction_factor(d2: float, epsilon: float) -> float:
    return 2.0 / (1.0 + d2 + epsilon)


@njit(cache=True)
def _repulsion_factor(d2: float, margin: float, temperature: float) -> float:
    z = (margin - d2) / temperature
    if z >= 0.0:
        sigmoid = 1.0 / (1.0 + np.exp(-z))
    else:
        exp_z = np.exp(z)
        sigmoid = exp_z / (1.0 + exp_z)
    return 2.0 * sigmoid / temperature


_BITSET_BYTES = 64 * 1024**2


def _sampling_graph(edges, n_samples):
    """Build unique undirected neighborhoods without changing attraction edges."""
    width = (n_samples + 7) // 8
    left, right = np.asarray(edges, dtype=np.int64).T
    # Cap both absolute memory and overhead relative to sparse storage.
    if width * n_samples <= min(_BITSET_BYTES, 64 * len(edges)):
        bits = np.zeros(n_samples * width, dtype=np.uint8)
        degree = _fill_bits(bits, width, edges, n_samples)
        return degree, np.arange(n_samples + 1, dtype=np.int64) * width, bits
    keys = np.unique(
        np.concatenate((left * n_samples + right, right * n_samples + left))
    )
    source, target = np.divmod(keys, n_samples)
    keep = source != target
    degree = np.bincount(source[keep], minlength=n_samples)
    indptr = np.r_[0, np.cumsum(degree)]
    dtype = np.int32 if n_samples <= np.iinfo(np.int32).max else np.int64
    return degree, indptr, target[keep].astype(dtype, copy=False)


@njit(cache=True)
def _fill_bits(bits, width, edges, n_samples):
    degree = np.zeros(n_samples, dtype=np.int64)
    for left, right in edges:
        pos = left * width + (right >> 3)
        mask = 1 << (right & 7)
        if left != right and not (bits[pos] & mask):
            bits[pos] |= mask
            bits[right * width + (left >> 3)] |= 1 << (left & 7)
            degree[left] += 1
            degree[right] += 1
    return degree


@njit(cache=True)
def _find_neighbor(indices: np.ndarray, start: int, stop: int, target: int) -> bool:
    # Numba specializes this branch by array element size.
    if indices.itemsize == 1:
        return (indices[start + (target >> 3)] & (1 << (target & 7))) != 0
    left = start
    right = stop
    while left < right:
        middle = (left + right) // 2
        value = indices[middle]
        if value < target:
            left = middle + 1
        else:
            right = middle
    return left < stop and indices[left] == target


@njit(cache=True)
def _sample_target(
    source: int, n_samples: int, indptr: np.ndarray, indices: np.ndarray
) -> int:
    # Rejection is fast for sparse graphs. Reservoir fallback remains exact for
    # unusually dense neighborhoods without allocating a complement array.
    for _ in range(32):
        target = np.random.randint(0, n_samples)
        if target != source and not _find_neighbor(
            indices, indptr[source], indptr[source + 1], target
        ):
            return target
    selected = -1
    available = 0
    for target in range(n_samples):
        if target == source or _find_neighbor(
            indices, indptr[source], indptr[source + 1], target
        ):
            continue
        available += 1
        if np.random.randint(0, available) == 0:
            selected = target
    return selected


@njit(cache=True)
def _active_edges_for_rank_epoch(
    grouped_edges: np.ndarray,
    rank_offsets: np.ndarray,
    phases: np.ndarray,
    epoch: int,
    schedule_by_rank: bool,
    shuffle_seed: int,
    buffer: np.ndarray,
    selected_ranks: np.ndarray,
) -> np.ndarray:
    """Fill a reusable edge schedule, returning only the active prefix."""
    if not schedule_by_rank:
        active = buffer
        for i in range(len(buffer)):
            active[i] = i
    else:
        cursor = 0
        for rank in range(1, len(rank_offsets)):
            if selected_ranks.size:
                if not selected_ranks[rank]:
                    continue
            elif epoch % rank != phases[rank]:
                continue
            start = rank_offsets[rank - 1]
            stop = rank_offsets[rank]
            for position in range(start, stop):
                buffer[cursor] = grouped_edges[position]
                cursor += 1
        active = buffer[:cursor]

    _shuffle_active(active, shuffle_seed)
    return active


@njit(cache=True)
def _shuffle_active(active, shuffle_seed):
    np.random.seed(shuffle_seed)
    for idx in range(len(active) - 1, 0, -1):
        swap = np.random.randint(0, idx + 1)
        value = active[idx]
        active[idx] = active[swap]
        active[swap] = value

@njit(cache=True)
def _sample_epoch_negatives(
    active: np.ndarray,
    edges: np.ndarray,
    degree: np.ndarray,
    indptr: np.ndarray,
    adjacency: np.ndarray,
    n_samples: int,
    negatives: np.ndarray,
    seed: int,
) -> int:
    """Fill the active prefix and return the number of sampled targets."""
    negative_ratio = negatives.shape[2]
    np.random.seed(seed)
    eligible_endpoints = 0
    for item in range(len(active)):
        edge_index = active[item]
        left = edges[edge_index, 0]
        right = edges[edge_index, 1]
        for endpoint_index in range(2):
            source = left if endpoint_index == 0 else right
            if degree[source] >= n_samples - 1:
                negatives[item, endpoint_index, :] = -1
                continue
            eligible_endpoints += 1
            for negative_index in range(negative_ratio):
                negatives[item, endpoint_index, negative_index] = _sample_target(
                    source, n_samples, indptr, adjacency
                )
    return eligible_endpoints * negative_ratio


@njit(cache=True)
def _recenter(embedding: np.ndarray) -> None:
    n_samples, n_components = embedding.shape
    for component in range(n_components):
        mean = 0.0
        for sample in range(n_samples):
            mean += embedding[sample, component]
        mean /= n_samples
        for sample in range(n_samples):
            embedding[sample, component] -= mean


@njit(cache=True)
def _apply_epoch_updates(
    embedding: np.ndarray,
    edges: np.ndarray,
    tree_ranks: np.ndarray,
    active: np.ndarray,
    negatives: np.ndarray,
    epoch: int,
    n_epochs: int,
    expected_active_edges: float,
    schedule_by_rank: bool,
    negative_count: int,
    learning_rate: float,
    lambda_rep: float,
    epsilon: float,
    margin: float,
    temperature: float,
    edge_weights: np.ndarray,
    use_edge_weights: bool,
) -> None:
    n_samples, n_components = embedding.shape
    # The mean-loss normalization divides per-coordinate updates by the graph
    # population. Undo that dilution so the configured learning rate remains a
    # usable per-sample step size as datasets grow. The factor of five was
    # calibrated against the former Adam default on representative embeddings.
    alpha = learning_rate * (5.0 * n_samples) * (1.0 - epoch / max(1, n_epochs))
    normalizer = (
        expected_active_edges if use_edge_weights else max(1.0, expected_active_edges)
    )
    positive_scale = (1.0 - lambda_rep) / normalizer
    negative_scale = lambda_rep / max(1, negative_count)

    for item in range(len(active)):
        edge_index = active[item]
        left = edges[edge_index, 0]
        right = edges[edge_index, 1]
        d2 = 0.0
        for component in range(n_components):
            delta = embedding[left, component] - embedding[right, component]
            d2 += delta * delta
        if use_edge_weights:
            edge_weight = edge_weights[edge_index]
        else:
            edge_weight = 1.0 / tree_ranks[edge_index] if not schedule_by_rank else 1.0
        attraction_factor = (
            alpha * positive_scale * edge_weight * _attraction_factor(d2, epsilon)
        )
        for component in range(n_components):
            delta = embedding[left, component] - embedding[right, component]
            update = attraction_factor * delta
            embedding[left, component] -= update
            embedding[right, component] += update

        for endpoint_index in range(2):
            source = left if endpoint_index == 0 else right
            for negative_index in range(negatives.shape[2]):
                target = negatives[item, endpoint_index, negative_index]
                if target < 0:
                    continue
                d2 = 0.0
                for component in range(n_components):
                    delta = embedding[source, component] - embedding[target, component]
                    d2 += delta * delta
                repulsion_factor = (
                    alpha * negative_scale * _repulsion_factor(d2, margin, temperature)
                )
                for component in range(n_components):
                    delta = embedding[source, component] - embedding[target, component]
                    update = repulsion_factor * delta
                    embedding[source, component] += update
                    embedding[target, component] -= update

    if n_samples:
        _recenter(embedding)


def optimize_embedding(
    embedding: np.ndarray,
    edges: np.ndarray,
    tree_ranks: np.ndarray,
    *,
    n_epochs: int,
    learning_rate: float,
    negative_ratio: int,
    lambda_rep: float,
    epsilon: float,
    margin: float,
    temperature: float,
    random_state: int | None,
    schedule_by_rank: bool = True,
    edge_weights: np.ndarray | None = None,
    progress_callback=None,
    timing_callback: Callable[[float, float], None] | None = None,
    sampled_msts_per_epoch: int | None = None,
    sampled_later_edges: int | None = None,
    coordinate_callback=None,
    snapshot_callback=None,
    snapshot_epochs=(),
) -> None:
    """Optimize in place using rank scheduling or explicit edge weights.

    With rank scheduling, optional edge weights are rank-independent
    multipliers. Without scheduling, they are absolute attraction weights.
    A sampled schedule always uses rank one and draws later ranks without
    replacement, with probabilities proportional to inverse rank per draw.
    """
    n_samples = embedding.shape[0]
    edge_pairs = np.asarray(edges, dtype=np.int64)
    ranks = np.asarray(tree_ranks, dtype=np.int64)
    direct_weights = (
        np.ones(len(edge_pairs), dtype=np.float64)
        if edge_weights is None
        else np.asarray(edge_weights, dtype=np.float64)
    )
    if (
        direct_weights.shape != (len(edge_pairs),)
        or not np.isfinite(direct_weights).all()
        or np.any(direct_weights <= 0)
    ):
        raise ValueError(
            "edge_weights must contain one finite positive value per edge."
        )
    use_edge_weights = edge_weights is not None
    phases = rank_phases(ranks, random_state)
    if use_edge_weights and schedule_by_rank:
        # In rank-scheduled mode, edge_weights are rank-independent
        # multipliers. Each rank-r edge is active once every r epochs.
        expected_active_edges = float(np.sum(direct_weights / ranks))
    elif use_edge_weights:
        # Without rank scheduling, edge_weights are absolute edge weights.
        expected_active_edges = float(np.sum(direct_weights))
    else:
        expected_active_edges = expected_active_edge_count(ranks)
    max_rank = int(np.max(ranks)) if ranks.size else 0
    rank_counts = np.bincount(ranks, minlength=max_rank + 1)
    rank_offsets = np.cumsum(rank_counts, dtype=np.int64)
    grouped_edges = np.argsort(ranks, kind="stable").astype(np.int64, copy=False)
    index_dtype = (
        np.int32 if max(n_samples, len(edges)) <= np.iinfo(np.int32).max else np.int64
    )
    select_ranks = _make_rank_sampler(
        rank_counts, sampled_msts_per_epoch, schedule_by_rank, random_state
    )
    edge_plan = None
    if sampled_later_edges is not None:
        if not schedule_by_rank or sampled_msts_per_epoch is not None:
            raise ValueError("Edge sampling requires rank scheduling without tree sampling.")
        edge_plan = _make_edge_plan(grouped_edges, rank_offsets, n_epochs,
                                    sampled_later_edges, random_state)
    capacity = len(edges) if edge_plan is None else int(rank_counts[1]) + edge_plan[3]
    active_buffer = np.empty(capacity, dtype=index_dtype)
    ratio = negative_ratio if lambda_rep > 0 else 0
    negatives = np.empty((0, 2, ratio), dtype=index_dtype)
    if ratio:
        degree, indptr, adjacency = _sampling_graph(edge_pairs, n_samples)
    seed_rng = np.random.RandomState(random_state)
    for epoch in range(n_epochs):
        shuffle_seed = int(seed_rng.randint(0, np.iinfo(np.int32).max))
        sampling_seed = int(seed_rng.randint(0, np.iinfo(np.int32).max))
        if edge_plan is not None:
            pools, quotas, ring, _ = edge_plan
            active = _active_edges_for_edge_plan(
                pools, rank_offsets, quotas[epoch], ring, shuffle_seed, active_buffer
            )
        else:
            selected = select_ranks()
            active = _active_edges_for_rank_epoch(
                grouped_edges,
                rank_offsets,
                phases,
                epoch,
                schedule_by_rank,
                shuffle_seed,
                active_buffer,
                selected,
            )
        if edge_plan is not None or selected.size:
            expected_active_edges = (
                float(direct_weights[active].sum())
                if use_edge_weights and len(active)
                else max(1, len(active))
            )
        sampling_started = perf_counter() if timing_callback is not None else 0.0
        negative_count = 0
        if ratio:
            if len(active) > len(negatives):
                capacity = min(len(active_buffer), max(len(active), 2 * len(negatives)))
                negatives = np.empty((capacity, 2, ratio), dtype=index_dtype)
            negative_count = _sample_epoch_negatives(
                active,
                edge_pairs,
                degree,
                indptr,
                adjacency,
                n_samples,
                negatives,
                sampling_seed,
            )
        sampling_elapsed = (
            perf_counter() - sampling_started if timing_callback is not None else 0.0
        )
        update_started = perf_counter() if timing_callback is not None else 0.0
        _apply_epoch_updates(
            embedding,
            edge_pairs,
            ranks,
            active,
            negatives,
            epoch,
            n_epochs,
            expected_active_edges,
            schedule_by_rank,
            negative_count,
            learning_rate,
            lambda_rep,
            epsilon,
            margin,
            temperature,
            direct_weights,
            use_edge_weights,
        )
        if timing_callback is not None:
            timing_callback(sampling_elapsed, perf_counter() - update_started)
        if coordinate_callback is not None and epoch + 1 in coordinate_callback:
            coordinate_callback(embedding, epoch + 1)
        if snapshot_callback is not None and epoch + 1 in snapshot_epochs:
            snapshot_callback(embedding.copy(), epoch + 1, n_epochs)
        if progress_callback is not None:
            progress_callback(epoch + 1, n_epochs)
