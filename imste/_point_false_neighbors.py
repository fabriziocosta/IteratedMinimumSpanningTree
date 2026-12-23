"""Bounded pointwise repair of added long links after a landmark fit."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.spatial import cKDTree
from sklearn.utils.validation import check_array

from .metrics import _false_distance_option, _false_pair_distances, _readonly, false_neighbor_rate


@dataclass(frozen=True)
class FalseNeighborRepairResult:
    """Best audited map, exact directed link counts, and number of attempted passes."""

    embedding: np.ndarray
    before: int
    after: int
    passes: int


def repair_false_neighbors(
    X, embedding, *, n_neighbors=10, radius_multiplier=3.0,
    min_source_distance=0.0, metric="euclidean", metric_params=None,
    max_passes=80, clearance=1.10, tether=.15, n_jobs=None,
) -> FalseNeighborRepairResult:
    """Move false contacts apart using bounded, tethered pointwise passes.

    Uses the same directed link definition as false_neighbor_rate. At each
    pass, a false pair is moved beyond the anchor's kth closest safe mapped
    neighbour. Only implicated points move. Returns the best map actually
    audited with the public metric; never returns a worse false-link count.
    Does not guarantee zero false links or preserve every other score.
    """
    if isinstance(max_passes, (bool, np.bool_)) or not isinstance(max_passes, (int, np.integer)) or max_passes < 0:
        raise ValueError("max_passes must be a nonnegative integer.")
    factor = _false_distance_option(clearance, "clearance")
    pull = _false_distance_option(tether, "tether")
    if factor <= 1 or pull <= 0:
        raise ValueError("clearance must exceed one and tether must be positive.")
    source = check_array(X, dtype=np.float64, accept_sparse=False if metric == "precomputed" else "csr")
    raw = check_array(embedding, dtype=np.float64)
    params = {} if metric_params is None else dict(metric_params)
    kwargs = dict(n_neighbors=n_neighbors, radius_multiplier=radius_multiplier,
                  min_source_distance=min_source_distance, metric=metric,
                  metric_params=params, n_jobs=n_jobs)
    initial = false_neighbor_rate(source, raw, **kwargs)
    before = int(initial.false_mask.sum())
    if not before or not max_passes:
        return FalseNeighborRepairResult(_readonly(raw.copy()), before, before, 0)

    k = int(n_neighbors)
    thresholds = initial.thresholds
    all_rows = np.arange(len(raw))
    centre = raw.mean(axis=0)
    scale = max(float(np.median(cKDTree(raw).query(raw,k=k+1)[0][:,-1])), 1e-12)
    z = (raw-centre)/scale
    best_count, best, previous, passes = before, raw.copy(), [], 0
    stagnant = 0

    def neighbors(tree, coords, anchors, count):
        mapped, ids = tree.query(coords[anchors], k=count+1)
        ranks = np.where(ids != anchors[:, None], np.arange(count+1), count+1)
        select = np.argsort(ranks, axis=1, kind="stable")[:, :count]
        ids = np.take_along_axis(ids,select,axis=1)
        mapped = np.take_along_axis(mapped,select,axis=1)
        distances = _false_pair_distances(
            source, np.repeat(anchors,count), ids.ravel(), metric, params,
        ).reshape(-1,count)
        threshold = thresholds[anchors,None]
        return mapped, ids, (distances > threshold) & ~np.isclose(distances,threshold,rtol=1e-12,atol=0)

    for step in range(max_passes+1):
        tree = cKDTree(z)
        _, near, bad = neighbors(tree,z,all_rows,k)
        count = int(bad.sum())
        if count < best_count:
            candidate = z*scale+centre
            audited = int(false_neighbor_rate(source,candidate,**kwargs).false_mask.sum())
            if audited < best_count:
                best, best_count, stagnant = candidate.copy(), audited, 0
        if not best_count or not count or step == max_passes or stagnant >= 16:
            break
        row, col = np.nonzero(bad)
        pending = np.unique(row)
        safe_radius = np.zeros(len(raw))
        # Grow the shortlist only for anchors that still lack enough safe peers.
        limit = min(len(raw)-1,max(256,2*k))
        width = min(32,limit)
        while len(pending):
            dist, _, far = neighbors(tree,z,pending,width)
            enough = (~far).sum(axis=1) >= k
            if enough.any():
                idx = np.argmax(np.cumsum(~far[enough],axis=1) >= k,axis=1)
                safe_radius[pending[enough]] = dist[enough,idx]
            if width >= limit:
                break
            pending = pending[~enough]
            width = min(2*width,limit)
        valid = safe_radius[row] > 0
        if not valid.any():
            break
        row,col = row[valid],col[valid]
        pairs = np.column_stack((row,near[row,col]))
        pairs.sort(axis=1)
        previous.append((pairs,np.maximum(safe_radius[row]*factor,.02)))
        previous = previous[-4:]
        pairs, inverse = np.unique(np.concatenate([a for a,_ in previous]),axis=0,return_inverse=True)
        margins = np.zeros(len(pairs))
        np.maximum.at(margins,inverse,np.concatenate([b for _,b in previous]))
        left,right = pairs.T
        current = z.copy()

        def objective(flat):
            coords = flat.reshape(z.shape)
            delta = coords[left]-coords[right]
            radii = np.sqrt(np.einsum("ij,ij->i",delta,delta)+1e-10)
            shortfall = np.maximum(margins-radii,0)
            gradient = pull*(coords-current)
            d = -(shortfall/radii)[:,None]*delta
            np.add.at(gradient,left,d)
            np.add.at(gradient,right,-d)
            return .5*(np.dot(shortfall,shortfall)+pull*np.square(coords-current).sum()),gradient.ravel()

        opt = minimize(objective,z.ravel(),jac=True,method="L-BFGS-B",options={"maxiter":14,"ftol":1e-7})
        if not np.isfinite(opt.fun) or not np.isfinite(opt.x).all():
            break
        z = opt.x.reshape(z.shape)
        passes += 1
        stagnant += 1
    return FalseNeighborRepairResult(_readonly(best),before,best_count,passes)
