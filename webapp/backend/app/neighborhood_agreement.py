"""Exact local neighborhood overlap between a saved feature matrix and map."""

import numpy as np
from scipy.sparse import issparse
from scipy.spatial.distance import cdist
from sklearn.metrics import pairwise_distances


def neighborhood_agreement(features, coordinates, center, k, metric="euclidean"):
    """Return ranked shared, false and missing neighbors for one anchor.

    Only a single distance vector per space is computed, not a quadratic
    distance matrix. Equal distances break ties by saved row order.
    """
    n = len(coordinates)
    if features.shape[0] != n:
        raise ValueError("Saved input rows do not match this map.")
    if metric not in {"euclidean", "cosine"}:
        raise ValueError("Unsupported source distance metric.")
    k = min(k, n - 1)
    source_distances = np.empty(n, dtype=np.float64)
    # Bound temporary dense memory even for large or memory-mapped features.
    batch_size = max(1, min(8192, 4_000_000 // max(1, features.shape[1])))
    anchor = features[center:center + 1]
    for start in range(0, n, batch_size):
        block = features[start:start + batch_size]
        distances = (cdist(anchor, block, metric="euclidean")
                     if metric == "euclidean" and not issparse(features)
                     else pairwise_distances(anchor, block, metric=metric, n_jobs=1))
        source_distances[start:start + len(distances.ravel())] = distances.ravel()
    map_distances = np.linalg.norm(coordinates - coordinates[center], axis=1)

    def ranked(distances):
        distances[center] = np.inf
        return [int(i) for i in np.argsort(distances, kind="stable")[:k]]

    source = ranked(source_distances)
    mapped = ranked(map_distances)
    source_rank = {i: rank for rank, i in enumerate(source, 1)}
    map_rank = {i: rank for rank, i in enumerate(mapped, 1)}
    result = []
    for category, indices in (
        ("shared", [i for i in mapped if i in source_rank]),
        ("false", [i for i in mapped if i not in source_rank]),
        ("missing", [i for i in source if i not in map_rank]),
    ):
        for i in indices:
            result.append({
                "row": i, "category": category,
                "source_rank": source_rank.get(i), "map_rank": map_rank.get(i),
                "source_distance": float(source_distances[i]), "map_distance": float(map_distances[i]),
            })
    return {"k": k, "shared": len(set(source) & set(mapped)), "neighbors": result}
