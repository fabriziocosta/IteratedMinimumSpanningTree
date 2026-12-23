"""Read-only quality diagnostics for finished Explorer maps."""

from itertools import combinations
import re
from warnings import catch_warnings, filterwarnings

import numpy as np
from scipy.cluster.hierarchy import cophenet, linkage
from scipy.sparse import issparse
from scipy.spatial.distance import pdist, squareform
from sklearn.cluster import KMeans
from sklearn.metrics import pairwise_distances, silhouette_score
from sklearn.preprocessing import normalize

from imste import embedding_knn_balanced_accuracy, false_neighbor_rate

MAX_ROWS = 3_000
MAX_CLASSES = 50


def class_columns_default(columns):
    normalized = [(re.sub(r"[^a-z0-9]", "", col.lower()), col) for col in columns]
    names = dict(normalized)
    for name in ("label", "labels", "class", "classes", "target", "category", "categories",
                 "groundtruth", "gt", "digit", "y"):
        if name in names:
            return names[name]
    return next((col for name, col in normalized if name.startswith(("label", "class", "target", "category"))), None)


def _panel(n, labels):
    if n <= MAX_ROWS:
        return np.arange(n)
    rng = np.random.default_rng(42)
    if labels is None:
        return np.sort(rng.choice(n, size=MAX_ROWS, replace=False))
    # Retain each class, then sample the remaining slots uniformly. This
    # accommodates singletons without failing an otherwise valid hierarchy audit.
    _, ids = np.unique(labels, return_inverse=True)
    order = rng.permutation(n)
    first = np.sort(np.unique(ids[order], return_index=True)[1])
    rest = np.ones(n, dtype=bool)
    rest[first] = False
    return np.sort(np.r_[order[first], order[rest][:MAX_ROWS - len(first)]])


def _source_groups(features, labels, distances, metric):
    # The paper's split rule: retain two groups only when each has >=15%
    # (and >=10 items) and their silhouette is at least 0.40 in source space.
    group = np.empty(len(labels), dtype=np.int32)
    count = 0
    geometry = normalize(features) if metric == "cosine" else features
    for label in np.unique(labels):
        rows = np.flatnonzero(labels == label)
        local = np.zeros(len(rows), dtype=np.int32)
        minimum = max(10, int(np.ceil(.15 * len(rows))))
        if len(rows) >= 2 * minimum and np.any(distances[np.ix_(rows, rows)] > 1e-12):
            with catch_warnings():
                filterwarnings("ignore", message=r"^(divide by zero|overflow|invalid value) encountered in matmul$",
                               category=RuntimeWarning, module=r"^sklearn\.utils\.extmath$")
                candidate = KMeans(n_clusters=2, n_init=10, random_state=0).fit_predict(geometry[rows])
            if (np.bincount(candidate, minlength=2) >= minimum).all():
                if silhouette_score(distances[np.ix_(rows, rows)], candidate, metric="precomputed") >= .40:
                    local = candidate
        group[rows] = count + local
        count += int(local.max()) + 1
    return [np.flatnonzero(group == k) for k in range(count)]


def _merge_order(distances, groups, triples):
    condensed = np.fromiter((distances[np.ix_(a, b)].mean() for a, b in combinations(groups, 2)), float)
    cophenetic = squareform(cophenet(linkage(condensed, method="average")))
    i, j, k = triples.T
    ranks = np.column_stack((cophenetic[i,j], cophenetic[i,k], cophenetic[j,k]))
    tied = np.isclose(ranks, ranks.min(axis=1, keepdims=True), rtol=1e-10, atol=0).sum(axis=1) != 1
    return np.where(tied, -1, ranks.argmin(axis=1))


def evaluate_run_quality(features, coordinates, labels=None, *, label_column=None, metric="euclidean"):
    """Use one fixed panel for all scores; do not touch fit settings or coordinates."""
    n = len(coordinates)
    result = dict(total_rows=n, sample_rows=0, label_column=label_column,
                  hierarchy=None, hierarchy_note=None, informative_triplets=0,
                  false_neighbor_rate=None, false_neighbor_note=None, false_links=0, neighbor_links=0,
                  knn_balanced_accuracy=None, knn_note=None)
    if labels is None:
        result["hierarchy_note"] = result["knn_note"] = "No class labels selected."
    elif any(x is None or (isinstance(x, str) and not x.strip()) for x in labels):
        labels = None
        result["hierarchy_note"] = result["knn_note"] = "The class column has missing values."
    else:
        labels = np.array([str(x) for x in labels])
        unique = len(np.unique(labels))
        if not 2 <= unique <= MAX_CLASSES:
            labels = None
            result["hierarchy_note"] = result["knn_note"] = f"Choose a column with 2–{MAX_CLASSES} classes."
    rows = _panel(n, labels)
    result["sample_rows"] = len(rows)
    y = coordinates[rows]
    if labels is not None:
        labels = labels[rows]
        _, counts = np.unique(labels, return_counts=True)
        if counts.min() >= 5:
            result["knn_balanced_accuracy"] = embedding_knn_balanced_accuracy(y, labels)
        else:
            result["knn_note"] = "5-fold scoring needs five scored points per class."

    if features is None or features.shape[0] != n:
        result["false_neighbor_note"] = result["hierarchy_note"] = "Original input features are unavailable."
        return result
    if len(rows) < 2:
        result["false_neighbor_note"] = "Needs at least two points."
        return result
    x = features[rows]
    k = min(10, len(rows) - 1)
    false = false_neighbor_rate(x, y, n_neighbors=k, metric=metric, radius_multiplier=3)
    result.update(false_neighbor_rate=false.rate, false_links=int(false.false_mask.sum()),
                  neighbor_links=int(false.false_mask.size), neighbor_count=k)

    if labels is not None:
        with catch_warnings():
            filterwarnings("ignore", message=r"^(divide by zero|overflow|invalid value) encountered in matmul$",
                           category=RuntimeWarning, module=r"^sklearn\.utils\.extmath$")
            d = (squareform(pdist(x, metric="euclidean"))
                 if metric == "euclidean" and not issparse(x)
                 else pairwise_distances(x, metric=metric, n_jobs=1))
        groups = _source_groups(x, labels, d, metric)
        if len(groups) >= 3:
            triples = np.array(list(combinations(range(len(groups)), 3)))
            source = _merge_order(d, groups, triples)
            valid = source >= 0
            if valid.any():
                mapped = _merge_order(squareform(pdist(y)), groups, triples[valid])
                result["informative_triplets"] = int(valid.sum())
                result["hierarchy"] = float(np.mean((mapped == source[valid]) + .5 * (mapped < 0)))
        if result["hierarchy"] is None:
            result["hierarchy_note"] = "Not enough distinguishable source-group triples."
    return result
