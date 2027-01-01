"""Orient a new viewport embedding in its parent's coordinate system."""

import numpy as np


def align_viewport_coordinates(coordinates, source_coordinates):
    """Least-squares similarity alignment, permitting rotation and reflection.

    Matching rows are already in the same order. A similarity transform keeps
    the local map geometry (relative distances) and does not change the source.
    """
    z = np.asarray(coordinates, dtype=np.float64)
    target = np.asarray(source_coordinates, dtype=np.float64)
    if z.shape != target.shape or z.ndim != 2 or z.shape[1] != 2:
        raise ValueError("Viewport alignment requires matching 2D coordinate rows.")
    if not len(z):
        return z.copy()
    if len(z) == 1:
        return target.copy()
    center = z.mean(axis=0)
    target_center = target.mean(axis=0)
    x, y = z - center, target - target_center
    norm = float(np.sum(x * x))
    if norm <= 1e-15 or not np.any(y):
        # No identifiable rotation/scale; retain the new geometry.
        return x + target_center
    u, singular, vt = np.linalg.svd(x.T @ y)
    scale = float(singular.sum()) / norm
    if scale <= 1e-12 or not np.isfinite(scale):
        return x + target_center
    return scale * (x @ u @ vt) + target_center
