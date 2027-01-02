"""Batched PyTorch optimizer for MPS and CUDA GPUs.

Each active-edge batch is applied simultaneously, with batches processed
sequentially. Negative targets are sampled on the selected GPU by rejecting graph neighbors;
rare dense-neighborhood fallbacks use an exact CPU complement sampler.
"""

from __future__ import annotations

from collections.abc import Callable
from time import perf_counter

import numpy as np
import torch

from ._optimizer import (
    _active_edges_for_rank_epoch,
    _active_edges_for_edge_plan,
    _make_edge_plan,
    _make_rank_sampler,
    expected_active_edge_count,
    rank_phases,
)


def _complement_target_from_ordinal(
    source: int,
    adjacency_keys: np.ndarray,
    n_samples: int,
    ordinal: int,
) -> int:
    """Map a complement ordinal without allocating a length-n availability mask."""
    start = int(source) * n_samples
    first = int(np.searchsorted(adjacency_keys, start, side="left"))
    last = int(np.searchsorted(adjacency_keys, start + n_samples, side="left"))
    blocked_keys = adjacency_keys[first:last]
    available_count = n_samples - 1 - len(blocked_keys)
    if not 0 <= ordinal < available_count:
        raise ValueError("ordinal must index an available non-neighbor.")

    low, high = 0, n_samples - 1
    while low < high:
        middle = (low + high) // 2
        blocked_through = int(
            np.searchsorted(blocked_keys, start + middle, side="right")
        )
        available_through = middle + 1 - blocked_through - int(source <= middle)
        if ordinal < available_through:
            high = middle
        else:
            low = middle + 1
    return low


def _sample_negative_targets_torch(
    active_pairs: torch.Tensor,
    degree: torch.Tensor,
    adjacency_keys: torch.Tensor,
    adjacency_keys_cpu: np.ndarray,
    n_samples: int,
    negative_ratio: int,
    seed: int,
    device_type: str,
) -> torch.Tensor:
    """Rejection-sample non-neighbors on GPU, with an exact CPU fallback."""
    n_edges = active_pairs.shape[0]
    if negative_ratio == 0:
        return torch.empty((n_edges, 2, 0), dtype=torch.long, device=device_type)

    sources = active_pairs.unsqueeze(2).expand(n_edges, 2, negative_ratio).reshape(-1)
    eligible = degree.index_select(0, sources) < n_samples - 1
    generator = torch.Generator(device=device_type)
    generator.manual_seed(seed)
    candidate_targets = torch.randint(
        n_samples,
        (sources.numel(), 4),
        dtype=torch.long,
        device=device_type,
        generator=generator,
    )
    candidate_sources = sources.unsqueeze(1).expand_as(candidate_targets)
    keys = candidate_sources * n_samples + candidate_targets
    locations = torch.searchsorted(adjacency_keys, keys.reshape(-1))
    in_bounds = locations < adjacency_keys.numel()
    bounded_locations = torch.clamp(locations, max=adjacency_keys.numel() - 1)
    blocked = adjacency_keys.index_select(0, bounded_locations) == keys.reshape(-1)
    blocked &= in_bounds
    valid = (
        (candidate_targets != candidate_sources)
        & ~blocked.reshape_as(candidate_targets)
        & eligible.unsqueeze(1)
    )
    has_candidate = valid.any(dim=1)
    selected = valid.to(torch.int64).argmax(dim=1)
    targets = candidate_targets.gather(1, selected.unsqueeze(1)).squeeze(1)
    invalid = ~has_candidate & eligible
    failed_positions = torch.nonzero(invalid, as_tuple=False).flatten()
    if failed_positions.numel():
        failed_sources = sources.index_select(0, failed_positions).cpu().numpy()
        failed_positions_cpu = failed_positions.cpu().numpy()
        fallback_rng = np.random.RandomState(seed)
        fallback_targets = np.empty(len(failed_sources), dtype=np.int64)
        for fallback_index, source in enumerate(failed_sources):
            available_count = n_samples - 1 - int(degree[int(source)])
            ordinal = int(fallback_rng.randint(available_count))
            fallback_targets[fallback_index] = _complement_target_from_ordinal(
                int(source), adjacency_keys_cpu, n_samples, ordinal
            )
        targets_cpu = targets.cpu().numpy()
        targets_cpu[failed_positions_cpu] = fallback_targets
        targets = torch.as_tensor(targets_cpu, dtype=torch.long, device=device_type)

    targets = targets.masked_fill(~eligible, -1)
    return targets.reshape(n_edges, 2, negative_ratio)


def optimize_embedding_torch(
    embedding: np.ndarray,
    edges: np.ndarray,
    tree_ranks: np.ndarray,
    *,
    device_type: str,
    n_epochs: int,
    batch_size: int,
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
    """Optimize coordinates on a GPU with batched, simultaneous edge updates."""
    if device_type == "mps":
        available = torch.backends.mps.is_available()
    elif device_type == "cuda":
        available = torch.cuda.is_available()
    else:
        raise ValueError("device_type must be either 'mps' or 'cuda'.")
    if not available:
        raise RuntimeError(f"device={device_type!r} requires an available PyTorch GPU backend.")

    n_samples = embedding.shape[0]
    edge_pairs = np.asarray(edges, dtype=np.int64)
    ranks = np.asarray(tree_ranks, dtype=np.int64)
    direct_weights = (
        np.ones(len(edge_pairs), dtype=np.float32)
        if edge_weights is None
        else np.asarray(edge_weights, dtype=np.float32)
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
        expected_active_edges = float(np.sum(direct_weights / ranks))
    elif use_edge_weights:
        expected_active_edges = float(np.sum(direct_weights))
    else:
        expected_active_edges = expected_active_edge_count(ranks)
    max_rank = int(np.max(ranks)) if ranks.size else 0
    rank_counts = np.bincount(ranks, minlength=max_rank + 1)
    rank_offsets = np.cumsum(rank_counts, dtype=np.int64)
    grouped_edges = np.argsort(ranks, kind="stable").astype(np.int64, copy=False)

    source = np.concatenate((edge_pairs[:, 0], edge_pairs[:, 1]))
    target = np.concatenate((edge_pairs[:, 1], edge_pairs[:, 0]))
    adjacency_keys_cpu = np.unique(
        source.astype(np.int64, copy=False) * n_samples + target
    )
    degree = np.bincount(
        adjacency_keys_cpu // n_samples, minlength=n_samples
    ).astype(np.int64, copy=False)

    device = torch.device(device_type)
    coordinates = torch.as_tensor(embedding, dtype=torch.float32, device=device)
    edge_tensor = torch.as_tensor(edge_pairs, dtype=torch.long, device=device)
    rank_tensor = torch.as_tensor(ranks, dtype=torch.float32, device=device)
    weight_tensor = torch.as_tensor(direct_weights, dtype=torch.float32, device=device)
    degree_tensor = torch.as_tensor(degree, dtype=torch.long, device=device)
    adjacency_keys = torch.as_tensor(
        adjacency_keys_cpu, dtype=torch.long, device=device
    )
    seed_rng = np.random.RandomState(random_state)
    optimizer_started = perf_counter()

    edge_plan = None
    if sampled_later_edges is not None:
        if not schedule_by_rank or sampled_msts_per_epoch is not None:
            raise ValueError("Edge sampling requires rank scheduling without tree sampling.")
        edge_plan = _make_edge_plan(grouped_edges, rank_offsets, n_epochs,
                                    sampled_later_edges, random_state)
    capacity = len(edges) if edge_plan is None else int(rank_counts[1]) + edge_plan[3]
    active_buffer = np.empty(capacity, dtype=np.int64)
    select_ranks = _make_rank_sampler(
        rank_counts, sampled_msts_per_epoch, schedule_by_rank, random_state
    )
    for epoch in range(n_epochs):
        shuffle_seed = int(seed_rng.randint(0, np.iinfo(np.int32).max))
        sampling_seed = int(seed_rng.randint(0, np.iinfo(np.int32).max))
        if edge_plan is not None:
            pools, quotas, ring, _ = edge_plan
            active = _active_edges_for_edge_plan(
                pools, rank_offsets, quotas[epoch], ring, shuffle_seed, active_buffer
            )
        else:
            selected_ranks = select_ranks()
            active = _active_edges_for_rank_epoch(
                grouped_edges,
                rank_offsets,
                phases,
                epoch,
                schedule_by_rank,
                shuffle_seed,
                active_buffer,
                selected_ranks,
            )
        if edge_plan is not None or selected_ranks.size:
            expected_active_edges = (
                float(direct_weights[active].sum())
                if use_edge_weights and len(active)
                else max(1, len(active))
            )
        active_pairs_cpu = edge_pairs[active]
        if negative_ratio > 0 and lambda_rep > 0.0:
            eligible_endpoints = int(
                np.count_nonzero(degree[active_pairs_cpu[:, 0]] < n_samples - 1)
                + np.count_nonzero(degree[active_pairs_cpu[:, 1]] < n_samples - 1)
            )
            negative_count = eligible_endpoints * negative_ratio
        else:
            negative_count = 0
        batch_seed_rng = np.random.RandomState(sampling_seed)
        for batch_start in range(0, len(active), batch_size):
            active_batch = active[batch_start : batch_start + batch_size]
            active_tensor = torch.as_tensor(
                active_batch, dtype=torch.long, device=device
            )
            active_pairs = edge_tensor.index_select(0, active_tensor)
            negatives_tensor = _sample_negative_targets_torch(
                active_pairs,
                degree_tensor,
                adjacency_keys,
                adjacency_keys_cpu,
                n_samples,
                negative_ratio if lambda_rep > 0.0 else 0,
                int(batch_seed_rng.randint(0, np.iinfo(np.int32).max)),
                device_type,
            )
            left = active_pairs[:, 0]
            right = active_pairs[:, 1]

            alpha = learning_rate * (5.0 * n_samples) * (1.0 - epoch / max(1, n_epochs))
            normalizer = (
                expected_active_edges
                if use_edge_weights
                else max(1.0, expected_active_edges)
            )
            positive_scale = (1.0 - lambda_rep) / normalizer
            negative_scale = lambda_rep / max(1, negative_count)
            updates = torch.zeros_like(coordinates)

            delta = coordinates.index_select(0, left) - coordinates.index_select(
                0, right
            )
            d2 = torch.sum(delta * delta, dim=1)
            if use_edge_weights:
                edge_weight = weight_tensor.index_select(0, active_tensor)
            elif schedule_by_rank:
                edge_weight = torch.ones_like(d2)
            else:
                edge_weight = torch.reciprocal(
                    rank_tensor.index_select(0, active_tensor)
                )
            attraction_factor = (
                alpha * positive_scale * edge_weight * (2.0 / (1.0 + d2 + epsilon))
            )
            positive_updates = attraction_factor.unsqueeze(1) * delta
            updates.index_add_(0, left, -positive_updates)
            updates.index_add_(0, right, positive_updates)

            if negatives_tensor.shape[2] > 0:
                sources = active_pairs.unsqueeze(2).expand_as(negatives_tensor)
                valid = negatives_tensor >= 0
                negative_sources = sources[valid]
                negative_targets = negatives_tensor[valid]
                negative_delta = coordinates.index_select(
                    0, negative_sources
                ) - coordinates.index_select(0, negative_targets)
                negative_d2 = torch.sum(negative_delta * negative_delta, dim=1)
                z = (margin - negative_d2) / temperature
                repulsion_factor = (
                    alpha * negative_scale * (2.0 / temperature) * torch.sigmoid(z)
                )
                negative_updates = repulsion_factor.unsqueeze(1) * negative_delta
                updates.index_add_(0, negative_sources, negative_updates)
                updates.index_add_(0, negative_targets, -negative_updates)

            coordinates.add_(updates)

        coordinates.sub_(coordinates.mean(dim=0, keepdim=True))
        if coordinate_callback is not None and epoch + 1 in coordinate_callback:
            snapshot = coordinates.cpu().numpy().copy()
            coordinate_callback(snapshot, epoch + 1)
            coordinates.copy_(torch.from_numpy(snapshot).to(device))
        if snapshot_callback is not None and epoch + 1 in snapshot_epochs:
            snapshot_callback(coordinates.cpu().numpy().copy(), epoch + 1, n_epochs)
        if progress_callback is not None:
            progress_callback(epoch + 1, n_epochs)

    if device_type == "mps":
        torch.mps.synchronize()
    else:
        torch.cuda.synchronize(device)
    embedding[...] = coordinates.cpu().numpy()
    if timing_callback is not None:
        # Per-batch GPU events can exhaust the Metal event pool on long fits.
        # Report synchronized wall time as one combined optimizer duration.
        timing_callback(0.0, perf_counter() - optimizer_started)
