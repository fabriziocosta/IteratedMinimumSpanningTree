"""Explorer's optional, label-free IMSTE/OpenTSNE post-fit pass."""

import numpy as np
from scipy import sparse
from sklearn.neighbors import NearestNeighbors

from imste.mst import iterated_graph_edges
from .live_embedding import preview_epochs


REFINEMENT_ITERATIONS = 1720

def refinement_checkpoints(transitions):
    """Nearest real OpenTSNE callback states, plus its exact returned result.

    Callbacks run before the numbered gradient update, every 20 iterations.
    Keeping that cadence avoids extra objective evaluations and changes to the
    existing optimizer schedule.
    """
    milestones = preview_epochs(REFINEMENT_ITERATIONS, transitions)
    if not milestones:
        return ()
    available = range(19, REFINEMENT_ITERATIONS, 20)
    return tuple(min(available, key=lambda x: abs(x - step)) for step in milestones[:-1]) + (REFINEMENT_ITERATIONS,)



def _neighbors(features, seed, jobs):
    n = features.shape[0]
    width = min(64, n - 1)
    if n <= 512:
        model = NearestNeighbors(n_neighbors=width, n_jobs=jobs).fit(features)
        distances, ids = model.kneighbors()
    else:
        if sparse.issparse(features):
            from pynndescent import NNDescent

            ids, distances = NNDescent(features.tocsr(), n_neighbors=width + 1,
                                       n_jobs=jobs, random_state=seed).neighbor_graph
        else:
            from rinnd import RINND

            ids, distances = RINND(
                np.ascontiguousarray(features, dtype=np.float32), n_neighbors=width + 1,
                n_trees=6, n_iters=12, max_candidates=width * 2, n_jobs=jobs,
                graph_only=True, random_state=seed,
            ).neighbor_graph
        valid = (ids >= 0) & (ids != np.arange(n)[:, None])
        order = np.argsort(np.where(valid, distances, np.inf), axis=1, kind="stable")[:, :width]
        ids = np.take_along_axis(ids, order, axis=1)
        distances = np.take_along_axis(np.where(valid, distances, np.inf), order, axis=1)
    if (ids < 0).any() or (ids == np.arange(n)[:, None]).any() or not np.isfinite(distances).all():
        raise ValueError("Local refinement could not build a complete neighbour list. Turn it off to fit plain IMSTE.")
    return ids.astype(np.int64, copy=False), distances.astype(np.float64, copy=False)


def refine_local_map(features, coordinates, *, seed, report, snapshot=None, transitions=0):
    """Return refined coordinates or None if a 2D map has too little structure.

    Replays the screened hybrid schedule using the features and starting map
    supplied by Explorer, independently of metadata, labels and the fit preset.
    """
    z = np.asarray(coordinates, dtype=np.float64)
    if z.shape != (features.shape[0], 2) or len(z) < 4:
        return None
    if not np.isfinite(z).all():
        raise ValueError("IMSTE returned non-finite coordinates before local refinement.")
    if not np.any(z != z[0]):
        return None
    try:
        from openTSNE import TSNEEmbedding, affinity
    except ImportError as exc:
        raise RuntimeError("Local refinement needs openTSNE. Relaunch Explorer to install it, or turn the option off.") from exc

    jobs = 3
    report("finding neighbours", 0.0)
    ids, distances = _neighbors(features, seed, jobs)
    if not distances.any():
        return None
    report("weighting spanning-tree links", .08)
    n, width = ids.shape
    graph = sparse.csr_matrix(
        (distances.ravel(), (np.repeat(np.arange(n), width), ids.ravel())), shape=(n, n),
    )
    edges, weights = iterated_graph_edges(graph, 2)
    left, right = edges.T
    trees = sparse.csr_matrix((np.tile(weights, 2), (np.r_[left, right], np.r_[right, left])), shape=(n, n))
    trees /= trees.sum()
    perplexities = sorted({min(p, max(1.0, width / 3)) for p in (8, 20)})
    local = affinity.joint_probabilities_nn(ids, distances, perplexities, n_jobs=jobs)
    mix = affinity.PrecomputedAffinities(.8 * local + .2 * trees)
    del graph, ids, distances, trees, local

    snapshots = refinement_checkpoints(transitions) if snapshot is not None else ()
    step_by_epoch = {epoch: i + 1 for i, epoch in enumerate(snapshots)}

    def callback(offset):
        def progress(steps, _error, _embedding):
            done = offset + steps
            report(f"{done:,} / 1,720 steps", .12 + .88 * done / REFINEMENT_ITERATIONS)
            # OpenTSNE reports immediately before applying this update.
            actual = done - 1
            if actual in step_by_epoch:
                snapshot(np.asarray(_embedding).copy(), actual, REFINEMENT_ITERATIONS, step_by_epoch[actual], len(snapshots))
            return False
        return progress

    report("optimizing", .12)
    initial = (z - z.mean(axis=0)) * (6 / max(z.std(), 1e-6))
    # Small maps spend less time on the Barnes–Hut tree than on the FFT grid.
    opt = TSNEEmbedding(initial, mix, n_jobs=jobs, random_state=seed,
                        negative_gradient_method="fft" if n >= 1000 else "bh")
    rate_scale = min(1.0, n / 1000)
    offset = 0
    for steps, rate, exaggeration in ((100, 700, 1), (180, 700, 1), (240, 700, 1),
                                     (240, 2800, 2.2), (360, 2800, 2.2), (600, 2800, 2.2)):
        opt.optimize(steps, inplace=True, learning_rate=rate * rate_scale, momentum=.8,
                     exaggeration=exaggeration, callbacks=callback(offset), callbacks_every_iters=20)
        offset += steps
    result = np.asarray(opt)
    if not np.isfinite(result).all():
        raise ValueError("Local refinement returned non-finite coordinates. Turn it off to fit plain IMSTE.")
    if snapshots:
        snapshot(result.copy(), REFINEMENT_ITERATIONS, REFINEMENT_ITERATIONS, len(snapshots), len(snapshots))
    return result
