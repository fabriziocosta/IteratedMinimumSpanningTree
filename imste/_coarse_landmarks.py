"""Global landmark layout on MST quotients and fading group translations."""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from sklearn.metrics import pairwise_distances

from ._multilevel import aggregate_features_by_group


def _landmarks(means, limit):
    """Farthest-first selection with bounded storage and deterministic ties."""
    n = means.shape[0]
    if n <= limit:
        return np.arange(n)
    out = np.empty(limit, dtype=np.intp)
    nearest = np.full(n, np.inf)
    next_id = 0
    for j in range(limit):
        out[j] = next_id
        distance = pairwise_distances(means, means[next_id:next_id+1], metric="euclidean")[:, 0]
        nearest = np.minimum(nearest, distance)
        nearest[out[:j+1]] = -1
        next_id = int(np.argmax(nearest))
    return np.sort(out)


def _mds_landmark_positions(distances, indices, n_components):
    """Classical landmark scaling, including all non-landmark rows."""
    squared = np.square(distances)
    landmarks = squared[indices]
    column = landmarks.mean(axis=0)
    cross = -.5*(squared-squared.mean(axis=1, keepdims=True)-column+column.mean())
    ev, vectors = np.linalg.eigh(cross[indices])
    chosen = np.flatnonzero(ev > max(ev[-1]*1e-10, 1e-12))[-n_components:][::-1]
    result = np.zeros((len(distances), n_components))
    result[:, :len(chosen)] = cross @ (vectors[:, chosen]/np.sqrt(ev[chosen]))
    return result


def align_group_layout(target, current, weights=None):
    """Weighted similarity alignment, allowing rotation and reflection."""
    if weights is None:
        weights = np.full(len(target), 1/len(target))
    target_mean = np.average(target, axis=0, weights=weights)
    current_mean = np.average(current, axis=0, weights=weights)
    a, b = target-target_mean, current-current_mean
    u, s, vt = np.linalg.svd((a*weights[:, None]).T @ b)
    at_size = np.sum(weights[:, None]*np.square(a))
    b_size = np.sum(weights[:, None]*np.square(b))
    scale = s.sum()/max(at_size, 1e-12)
    # If orientations have little covariance, do not shrink a nontrivial fit.
    optional_scale = np.sqrt(b_size/max(at_size, 1e-12))
    if optional_scale > 0:
        scale = np.clip(scale, .75*optional_scale, 1.25*optional_scale)
    return (a @ (u @ vt))*scale+current_mean


def layout_coarse_landmarks(z, features, groups, *, power, max_landmarks=64):
    """Fit multi-range source distances and ranks on existing coarse groups.

    The transformed targets expand nearby distances relative to distant ones.
    No classes are used. Work scales with groups times the landmark budget,
    not with the full original point set squared.
    """
    if len(z) < 4:
        return None
    means = aggregate_features_by_group(features, groups)
    indices = _landmarks(means, max_landmarks)
    d = pairwise_distances(means, means[indices], metric="euclidean")
    d[indices, np.arange(len(indices))] = 0.
    positive = d[d > 1e-12]
    if not positive.size:
        return None
    targets = (d/np.median(positive))**power
    seed = _mds_landmark_positions(targets, indices, z.shape[1])
    if not np.isfinite(seed).all() or np.ptp(seed, axis=0).max() < 1e-10:
        return None
    # Equalise near/mid/far contributions rather than letting far pairs
    # dominate. Relative residuals assign more importance to local scale.
    row = np.repeat(np.arange(len(z)), len(indices))
    col = np.tile(indices, len(z))
    target = targets.ravel()
    w = 1/np.maximum(target, .22)**2
    w[row == col] = 0
    w /= w.sum()
    order = np.argsort(d, axis=1, kind="stable")
    rank_cols = np.minimum((len(indices)*np.array([.1, .25, .45, .65, .85])).astype(int),
                           len(indices)-1)
    ranks = indices[order[:, rank_cols]]
    ri = np.repeat(np.arange(len(z)), len(rank_cols)-1)
    ra, rb = ranks[:, :-1].ravel(), ranks[:, 1:].ravel()
    # Do not assert an order for near ties in the source distances.
    ranked_d = np.take_along_axis(d, order[:, rank_cols], axis=1)
    valid = (ranked_d[:, 1:] > 1.03 * ranked_d[:, :-1] + 1e-12).ravel()
    ri, ra, rb = ri[valid], ra[valid], rb[valid]

    def objective(flat):
        y = flat.reshape(seed.shape)
        dx = y[row]-y[col]
        r = np.sqrt(np.einsum("ij,ij->i", dx, dx)+1e-8)
        residual = r-target
        stress = .5*np.dot(w,np.square(residual))
        updates = ((w*residual/r)[:, None])*dx
        gradient = np.zeros_like(y)
        np.add.at(gradient,row,updates)
        np.add.at(gradient,col,-updates)
        if len(ri):
            a,b = y[ri]-y[ra],y[ri]-y[rb]
            sa = np.einsum("ij,ij->i",a,a)+1e-6
            sb = np.einsum("ij,ij->i",b,b)+1e-6
            gap = np.maximum(.5*np.log(sa/sb) + .025, 0.)
            strength = .12/len(ri)
            stress += .5*strength*np.dot(gap,gap)
            ga,gb = (strength*gap/sa)[:,None]*a,(strength*gap/sb)[:,None]*b
            np.add.at(gradient,ri,ga-gb)
            np.add.at(gradient,ra,-ga)
            np.add.at(gradient,rb,gb)
        return stress,gradient.ravel()

    before,_ = objective(seed.ravel())
    opt = minimize(objective,seed.ravel(),jac=True,method="L-BFGS-B",
                   options={"maxiter":55,"ftol":1e-8})
    accepted = np.isfinite(opt.fun) and np.isfinite(opt.x).all() and opt.fun <= before
    result = opt.x.reshape(seed.shape) if accepted else seed
    if np.isfinite(result).all():
        old = z.astype(np.float64)
        counts = np.bincount(groups, minlength=len(z))
        return align_group_layout(result,old,counts/counts.sum()), {
            "landmarks": len(indices), "landmark_groups": len(z),
            "landmark_loss_before": float(before), "landmark_loss_after": float(opt.fun if accepted else before),
        }
    return None


class FadingGroupTranslations:
    """Apply sparse, decaying centroid shifts without changing within-group offsets."""

    def __init__(self, groups, target, n_epochs, fraction):
        self.groups = np.asarray(groups,dtype=np.intp)
        self.target = np.asarray(target,dtype=np.float64)
        count = np.bincount(groups,minlength=len(target))
        self.weights = count/count.sum()
        end = min(n_epochs-1, int(np.floor(n_epochs*fraction)))
        steps = np.unique(np.linspace(1,end,min(12,end),dtype=int)) if end > 0 else []
        self.schedule = {int(i): .6*(1-i/(end+1)) for i in steps}
        self.applied = 0

    def __contains__(self, completed_epoch):
        return completed_epoch in self.schedule

    def __call__(self, coordinates, completed_epoch):
        current = aggregate_features_by_group(coordinates,self.groups).astype(np.float64)
        target = align_group_layout(self.target,current,self.weights)
        coordinates[:] += (self.schedule[completed_epoch]*(target-current))[self.groups]
        self.applied += 1


def initialize_local_charts(embedding, features, groups, *, scale):
    """Open a local 2D chart in each MST group without moving its centre.

    One common magnification follows the scale of nearby coarse groups.
    Groupwise Procrustes chooses orientation only; it cannot squash a chart.
    """
    from scipy.sparse import issparse
    from scipy.spatial import cKDTree
    from sklearn.utils.extmath import randomized_svd

    n = int(groups.max()) + 1
    if embedding.shape[1] != 2 or features.shape[1] < 2 or n < 4:
        return 0
    centres = aggregate_features_by_group(embedding, groups).astype(np.float64)
    means = aggregate_features_by_group(features, groups)
    if issparse(means):
        # Large sparse feature spaces use a sparse-capable exact neighbour index.
        from sklearn.neighbors import NearestNeighbors

        k = min(5, n - 1)
        distance, nearby = NearestNeighbors(n_neighbors=k).fit(means).kneighbors()
    else:
        distance, nearby = cKDTree(means).query(means, k=min(6, n))
        distance, nearby = distance[:, 1:], nearby[:, 1:]
    mapped = np.linalg.norm(centres[:, None] - centres[nearby], axis=2)
    valid = distance > 1e-9
    if not valid.any():
        return 0
    world_scale = float(np.median(mapped[valid] / distance[valid]))
    if world_scale <= 1e-12:
        return 0
    order = np.argsort(groups, kind="stable")
    nodes = np.split(order, np.cumsum(np.bincount(groups))[:-1])
    opened = 0
    for i, idx in enumerate(nodes):
        if len(idx) < 4 or len(idx) * features.shape[1] > 2_000_000:
            continue
        points = features[idx].toarray() if issparse(features) else np.asarray(features[idx])
        mean = means[i].toarray().ravel() if issparse(means) else means[i]
        points = points - mean
        if min(points.shape) <= 64:
            u, singular, _ = np.linalg.svd(points, full_matrices=False)
        else:
            u, singular, _ = randomized_svd(points, n_components=2, random_state=0)
        if len(singular) < 2 or singular[1] < 1e-10:
            continue
        chart = u[:, :2] * singular[:2]
        old = embedding[idx] - centres[i]
        a, _, vt = np.linalg.svd(chart.T @ old)
        chart = chart @ (a @ vt)
        chart -= chart.mean(axis=0)
        chart *= world_scale * scale
        cap = max(float(np.median(mapped[i])) * 1.35, 1e-9)
        spread = np.sqrt(np.mean(np.sum(chart**2, axis=1)))
        embedding[idx] = centres[i] + chart * min(1., cap/max(spread, 1e-9))
        opened += 1
    return opened
