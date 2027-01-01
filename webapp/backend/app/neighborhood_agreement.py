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


def agreement_fractions(features, coordinates, k=15, metric="euclidean", progress=None):
    """Exact, bounded-memory neighborhood overlap for every saved map row.

    Brute-force queries use sklearn's optimized top-k reduction (not a dense
    NxN matrix). Low-dimensional queries use its exact tree backend. Match the
    single-anchor inspector's stable saved-row tie rule at the k boundary.
    """
    from sklearn.neighbors import NearestNeighbors
    from threadpoolctl import threadpool_limits

    xy = np.asarray(coordinates, dtype=np.float64)
    n = len(xy)
    if features.shape[0] != n:
        raise ValueError("Saved input rows do not match this map.")
    if metric not in {"euclidean", "cosine"}:
        raise ValueError("Unsupported source distance metric.")
    k = min(k, n - 1)
    if k <= 0:
        return np.zeros(n, dtype=np.float32)
    query_k = min(n, k + 2)
    source = features.astype(np.float64) if issparse(features) else np.asarray(features, dtype=np.float64, order="C")
    result = np.empty(n, dtype=np.float32)
    def top(row, distance, index):
        valid = index != row
        distance, index = distance[valid], index[valid]
        order = np.lexsort((index, distance))
        distance, index = distance[order], index[order]
        tied = len(distance) > k and np.isclose(distance[k-1], distance[k], rtol=1e-10, atol=1e-12)
        return index[:k], tied

    with threadpool_limits(limits=4):
        input_index = NearestNeighbors(n_neighbors=query_k, metric=metric, n_jobs=1).fit(source)
        map_index = NearestNeighbors(n_neighbors=query_k, metric="euclidean", algorithm="kd_tree", n_jobs=1).fit(xy)
        # Smaller batches for cosine/sparse matrices cap dense temporary output.
        batch = max(1, min(512, 4_000_000 // n))
        for start in range(0, n, batch):
            end = min(n, start + batch)
            sd, si = input_index.kneighbors(source[start:end])
            md, mi = map_index.kneighbors(xy[start:end])
            for offset, row in enumerate(range(start, end)):
                a, tied_a = top(row, sd[offset], si[offset])
                b, tied_b = top(row, md[offset], mi[offset])
                if tied_a or tied_b:
                    # Exact single-anchor fallback resolves boundary ties by row.
                    result[row] = neighborhood_agreement(features, xy, row, k, metric)["shared"] / k
                else:
                    result[row] = len(set(a) & set(b)) / k
            if progress is not None:
                progress(end / n)
    return result
