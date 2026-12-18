"""Checkpointed top-k recall refinement for 2D IMSTE embeddings."""

from dataclasses import dataclass
from collections.abc import Callable

import numpy as np
from sklearn.neighbors import NearestNeighbors

STEPS = 600
CHECKPOINT_EVERY = 25
K = 10


@dataclass(frozen=True)
class RecallRefinement:
    coordinates: np.ndarray
    checkpoint: int
    recall: float
    initial_recall: float


def _near(X, k):
    return (
        NearestNeighbors(n_neighbors=k, algorithm="kd_tree", n_jobs=1)
        .fit(X)
        .kneighbors()
    )


def _contains(proposed, true):
    return (true[:, :, None] == proposed[:, None, :]).any(axis=2)


def _feature_neighbours(features, metric, report, *, k=K):
    # Limit query blocks so we never materialize the full pairwise matrix.
    # Explicit queries may include the query itself, so remove it by row ID.
    n = features.shape[0]
    model = NearestNeighbors(
        n_neighbors=k + 1, algorithm="brute", metric=metric, n_jobs=1
    ).fit(features)
    target = np.empty((n, k), dtype=np.intp)
    for begin in range(0, n, 512):
        end = min(n, begin + 512)
        rows = np.arange(begin, end)
        indices = model.kneighbors(features[begin:end], return_distance=False)
        keep = indices != rows[:, None]
        # With more than k+1 identical points, self can be absent.
        keep[:, -1] &= ~keep.all(axis=1)
        target[begin:end] = indices[keep].reshape(-1, k)
        report(end / n)
    return target


def refine_recall(
    features,
    coordinates,
    *,
    metric="euclidean",
    k=K,
    steps=STEPS,
    progress: Callable[[str, float], None] | None = None,
):
    """Keep the earliest layout with the highest k-neighbour recall.

    The reference uses only the input features, not metadata or labels. The
    coordinate graph itself is not changed. On large or high-dimensional
    inputs the exact feature search can be the dominant cost.
    """
    if coordinates.shape[1] != 2 or len(coordinates) <= k + 1:
        return None

    def report(stage, fraction):
        if progress:
            progress(stage, fraction)

    report("finding reference neighbours", 0.0)
    target = _feature_neighbours(
        features, metric, lambda f: report("finding reference neighbours", 0.20 * f), k=k
    )
    best = None
    best_count = initial_count = -1
    best_step = 0

    def snapshot(step, xy):
        nonlocal best, best_count, best_step, initial_count
        # Use the same precision in which Explorer saves the selected map.
        xy = np.asarray(xy, dtype=np.float32)
        _, mapped = _near(xy, k)
        # Chunk the membership comparison, with no additional graph.
        hits = sum(
            int(_contains(mapped[i : i + 8192], target[i : i + 8192]).sum())
            for i in range(0, len(xy), 8192)
        )
        if step == 0:
            initial_count = hits
        if hits > best_count:
            best, best_count, best_step = xy, hits, step
        report("refining neighbour recall", 0.20 + 0.80 * (step / steps if steps else 1.0))

    _rank(coordinates, target, steps, snapshot)
    total = target.size
    return RecallRefinement(best, best_step, best_count / total, initial_count / total)


def _rank(Y, true, steps, snapshot):
    k = true.shape[1]
    # Keep the candidate window beyond the k-th neighbour, even for k >= 30.
    window, cap, count = max(30, k + 20), 2.6, min(2, k)
    initial = np.asarray(Y, dtype=float)
    ds, start = _near(initial, k)
    scale = max(float(np.median(ds[:, -1])), 1e-12)
    center = initial.mean(axis=0)
    Z0 = (initial - center) / scale
    Z = Z0.copy()
    radius = np.maximum(ds[:, -1] / scale, 0.15)
    moment = np.zeros_like(Z)
    second = moment.copy()
    rows = np.arange(len(Z))
    protected = _contains(start, true)
    if snapshot is not None:
        snapshot(0, initial.copy())
    if protected.all():
        if snapshot is not None:
            for step in range(CHECKPOINT_EVERY, steps, CHECKPOINT_EVERY):
                snapshot(step, initial.copy())
            if steps:
                snapshot(steps, initial.copy())
        return initial.copy()
    pr, pc = np.nonzero(protected)
    pt = true[pr, pc]
    for step in range(1, steps + 1):
        if step % 4 == 1:
            _, close = _near(Z, min(window, len(Z) - 1))
            top = close[:, :k]
            placed = _contains(top, true)
            eligible = _contains(close, true) & ~placed
            intruder = ~_contains(true, top)
            pd = ((Z[:, None] - Z[true]) ** 2).sum(axis=2)
            pi = np.argsort(np.where(eligible, pd, np.inf), axis=1, kind="stable")[
                :, :count
            ]
            qi = np.argsort(~intruder[:, ::-1], axis=1, kind="stable")[:, :count]
            valid = eligible[rows[:, None], pi] & intruder[:, ::-1][rows[:, None], qi]
            a = np.repeat(rows, count)[valid.ravel()]
            p = true[rows[:, None], pi][valid]
            q = top[:, ::-1][rows[:, None], qi][valid]
            pq = close[pr, k - 1 + placed[pr, pc].astype(int)]
        g = 0.15 * (Z - Z0) / radius[:, None] ** 2
        dp = Z[a] - Z[p]
        dq = Z[a] - Z[q]
        nor = radius[a] ** 2
        u = ((dp**2).sum(axis=1) - (dq**2).sum(axis=1)) / nor
        w = (1 / (1 + np.exp(-5 * np.clip(u + 0.05, -50, 50))) / nor)[:, None]
        np.add.at(g, a, 2 * w * (dp - dq))
        np.add.at(g, p, -2 * w * dp)
        np.add.at(g, q, 2 * w * dq)
        d = Z[pr] - Z[pt]
        v = Z[pr] - Z[pq]
        nor = radius[pr] ** 2
        margin = ((d**2).sum(axis=1) - (v**2).sum(axis=1)) / nor + 0.02
        w = (0.25 * np.maximum(margin, 0) / nor)[:, None]
        np.add.at(g, pr, 2 * w * d)
        np.add.at(g, pt, -2 * w * d)
        moment = 0.9 * moment + 0.1 * g
        second = 0.999 * second + 0.001 * g * g
        Z -= (
            0.035
            * radius[:, None]
            * moment
            / (1 - 0.9**step)
            / (np.sqrt(second / (1 - 0.999**step)) + 1e-8)
        )
        delta = Z - Z0
        Z = (
            Z0
            + delta
            * np.minimum(
                1.0, cap * radius / np.maximum(np.linalg.norm(delta, axis=1), 1e-12)
            )[:, None]
        )
        if snapshot is not None and (step % CHECKPOINT_EVERY == 0 or step == steps):
            snapshot(step, Z * scale + center)
    return Z * scale + center
