"""Optional 2D presentation pass; never called by the estimator."""

from numbers import Integral
import numpy as np
from scipy.spatial import cKDTree
from sklearn.utils.validation import check_array


def _squared_distances(features, left, right):
    out = np.empty(len(left), dtype=float)
    for start in range(0, len(left), 16384):
        span = slice(start, start + 16384)
        delta = features[left[span]] - features[right[span]]
        out[span] = np.einsum("ij,ij->i", delta, delta)
    return out


def _neighbours(coords, k):
    distances, indices = cKDTree(coords).query(coords, k=k + 1)
    return distances, indices


def decrowd_embedding(
    embedding, features=None, *, n_neighbors=16, n_steps=12, strength=0.65,
    progress_callback=None,
):
    """Gently separate crowded points on an existing 2D map, without labels.

    Work only on short edges in the current 2D neighbour graph. Symmetric
    repulsion tapers to zero at a radius derived from the original layout.
    Optional original-space features damp pushes between nearby feature-space
    points, relative to the feature distances of their initial 2D neighbours.
    A tether and displacement cap keep points near their original positions.

    The input, row order and estimator are unchanged. Use this as a display
    option, not a replacement for fitting an embedding. A zero strength or
    zero steps returns a copy. With no distinct positions, the map is unchanged.
    If provided, progress_callback receives (completed_steps, total_steps)
    after each completed iteration.
    """
    raw = check_array(embedding, dtype=np.float64, copy=True)
    if raw.shape[1] != 2:
        raise ValueError("embedding must have two columns.")
    if isinstance(n_neighbors, bool) or not isinstance(n_neighbors, Integral) or n_neighbors < 1:
        raise ValueError("n_neighbors must be a positive integer.")
    if isinstance(n_steps, bool) or not isinstance(n_steps, Integral) or n_steps < 0:
        raise ValueError("n_steps must be a nonnegative integer.")
    if not np.isfinite(strength) or not 0 <= strength <= 1:
        raise ValueError("strength must be between zero and one.")
    if features is not None:
        features = check_array(features, dtype=np.float64)
        if len(features) != len(raw):
            raise ValueError("features and embedding must have the same number of rows.")
    n = len(raw)
    if not n_steps or not strength or n < 2:
        return raw
    k = min(n_neighbors, n - 1)
    distances, ind = _neighbours(raw, k)
    scale_candidates = distances[:, -1]
    positive = scale_candidates[scale_candidates > 0]
    if not len(positive):
        unique = np.unique(raw, axis=0)
        if len(unique) == 1:
            return raw
        positive = cKDTree(unique).query(unique, k=2)[0][:, 1]
    radius = 0.7 * np.median(positive)
    if not np.isfinite(radius) or radius <= 0:
        return raw
    feature_scale = None
    ids = np.arange(n)
    if features is not None:
        start = np.repeat(ids, k + 1)
        local = _squared_distances(features, start, ind.ravel()).reshape(n, k + 1)
        local[ind == ids[:, None]] = np.nan
        feature_scale = np.nanpercentile(local, 25, axis=1)

    coords = raw.copy()
    normalize_eps = radius * 1e-12
    for step in range(n_steps):
        ds, js = _neighbours(coords, k)
        ii, jj = np.broadcast_to(ids[:, None], js.shape), js
        active = (ii != jj) & (ds < radius)
        a, b = ii[active], jj[active]
        if not len(a):
            break
        undirected = np.unique(np.minimum(a, b) * n + np.maximum(a, b))
        a, b = undirected // n, undirected % n
        delta = coords[a] - coords[b]
        length = np.hypot(delta[:, 0], delta[:, 1])
        coincident = length <= normalize_eps
        if coincident.any():
            # A stable antisymmetric push even when a pair has no direction.
            phase = 2 * np.pi * np.remainder(undirected[coincident] * 0.6180339887498949, 1)
            delta[coincident] = normalize_eps * np.column_stack((np.cos(phase), np.sin(phase)))
        ratio = length / radius
        weight = 0.9 * np.maximum(1 - ratio, 0) / (1 + ratio**2)
        if feature_scale is not None:
            square = _squared_distances(features, a, b)
            reference = np.maximum(feature_scale[a], feature_scale[b])
            # Shorter feature distances get less repulsion; long edges keep most of it.
            gate = np.divide(square, square + reference, out=np.zeros_like(square),
                             where=(square + reference) > 0)
            weight *= 0.2 + 0.8 * gate
        vectors = (radius * weight / np.maximum(length, normalize_eps))[:, None] * delta
        degree = np.bincount(a, minlength=n) + np.bincount(b, minlength=n)
        push = np.column_stack([
            np.bincount(a, weights=vectors[:, j], minlength=n)
            - np.bincount(b, weights=vectors[:, j], minlength=n)
            for j in range(2)
        ]) / np.sqrt(np.maximum(degree[:, None], 1))
        displacement = (coords - raw) * (1 - 0.14 * strength) + strength * push
        magnitude = np.hypot(displacement[:, 0], displacement[:, 1])
        cap = 1.75 * radius * strength
        scale = np.minimum(1, cap / np.maximum(magnitude, normalize_eps))
        coords = raw + displacement * scale[:, None]
        if progress_callback is not None:
            progress_callback(step + 1, n_steps)
    return coords
