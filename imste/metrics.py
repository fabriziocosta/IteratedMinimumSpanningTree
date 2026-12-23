"""Label-aware and label-free evaluation of a fitted embedding."""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral, Real

from joblib import effective_n_jobs
import numpy as np
from scipy.cluster.hierarchy import cut_tree, linkage
from scipy.spatial import cKDTree
from scipy.spatial.distance import pdist, squareform
from scipy.sparse import issparse
from scipy.stats import rankdata
from sklearn.metrics import adjusted_rand_score, balanced_accuracy_score, pairwise_distances
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
from sklearn.utils.validation import check_array


def embedding_knn_balanced_accuracy(
    embedding, labels, *, n_neighbors: int = 5, n_splits: int = 5,
    random_state: int = 0,
) -> float:
    """Mean stratified-fold balanced accuracy of Euclidean k-NN on a fixed map.

    Rows of `embedding` and `labels` must be aligned. Use the same rows, row
    order, fold count, and seed to compare maps. The classifier uses uniform
    voting and never sees its test fold's labels. This evaluates label
    separability on a precomputed map, not out-of-sample embedding quality.
    Returns a fraction in [0, 1].
    """
    coordinates = check_array(embedding, dtype=np.float64)
    y = np.asarray(labels)
    if y.ndim != 1 or len(y) != len(coordinates):
        raise ValueError("labels must be one-dimensional and align with embedding rows.")
    if isinstance(n_splits, bool) or not isinstance(n_splits, Integral) or n_splits < 2:
        raise ValueError("n_splits must be an integer of at least 2.")
    if isinstance(n_neighbors, bool) or not isinstance(n_neighbors, Integral) or n_neighbors < 1:
        raise ValueError("n_neighbors must be a positive integer.")
    _, counts = np.unique(y, return_counts=True)
    if len(counts) < 2 or counts.min() < n_splits:
        raise ValueError("Need at least two classes and n_splits examples in each class.")
    smallest_train = len(y) - (len(y) + n_splits - 1) // n_splits
    if n_neighbors > smallest_train:
        raise ValueError("n_neighbors cannot exceed the size of the smallest training fold.")
    folds = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    model = KNeighborsClassifier(n_neighbors=n_neighbors, algorithm="kd_tree")
    scores = [
        balanced_accuracy_score(y[test], model.fit(coordinates[train], y[train]).predict(coordinates[test]))
        for train, test in folds.split(coordinates, y)
    ]
    return float(np.mean(scores))


def _readonly(array: np.ndarray) -> np.ndarray:
    array.setflags(write=False)
    return array


@dataclass(frozen=True)
class ClassRivalRanks:
    """A directed class-by-class rank profile for one representation.

    `classes` gives the row and column order of `ranks`. A row is the source
    class, a column is the rival, and a smaller rank means a closer rival.
    The diagonal is NaN. `class_counts` gives sample sizes in the same order.
    `sample_indices` identifies the rows used as both queries and references.
    """

    classes: np.ndarray
    ranks: np.ndarray
    class_counts: np.ndarray
    sample_indices: np.ndarray
    sample_labels: np.ndarray
    n_neighbors: int
    aggregation: str

    def compare(
        self, embedding: ClassRivalRanks, *, tie_tolerance: float = 1e-9
    ) -> ClassRivalOrderResult:
        """Compare another profile for the same rows; this profile is the reference.

        Exclude reference ties and give an embedding tie half credit. Classes
        with no comparable rival pairs have a NaN score and do not enter the
        macro average. The tolerance is absolute, in rank units.
        """
        if not isinstance(embedding, ClassRivalRanks):
            raise TypeError("embedding must be a ClassRivalRanks profile.")
        if (
            not np.array_equal(self.classes, embedding.classes)
            or not np.array_equal(self.sample_indices, embedding.sample_indices)
            or not np.array_equal(self.sample_labels, embedding.sample_labels)
        ):
            raise ValueError("Compare profiles with the same sampled rows and labels.")
        if self.n_neighbors != embedding.n_neighbors or self.aggregation != embedding.aggregation:
            raise ValueError("Compare profiles with the same n_neighbors and aggregation.")
        if (
            not isinstance(tie_tolerance, Real)
            or isinstance(tie_tolerance, (bool, np.bool_))
            or not np.isfinite(tie_tolerance)
            or tie_tolerance < 0
        ):
            raise ValueError("tie_tolerance must be finite and nonnegative.")

        n_classes = len(self.classes)
        left, right = np.triu_indices(n_classes - 1, k=1)
        scores = np.full(n_classes, np.nan)
        comparable = np.zeros(n_classes, dtype=np.intp)
        ties = np.zeros(n_classes, dtype=np.intp)
        codes = np.arange(n_classes)
        for i in codes:
            rivals = codes[codes != i]
            ref = self.ranks[i, rivals[left]] - self.ranks[i, rivals[right]]
            low = embedding.ranks[i, rivals[left]] - embedding.ranks[i, rivals[right]]
            valid = np.abs(ref) > tie_tolerance
            comparable[i] = valid.sum()
            if comparable[i]:
                ref, low = ref[valid], low[valid]
                low_tied = np.abs(low) <= tie_tolerance
                ties[i] = low_tied.sum()
                correct = np.count_nonzero(~low_tied & (np.sign(ref) == np.sign(low)))
                scores[i] = (correct + .5 * ties[i]) / comparable[i]
        valid_classes = comparable > 0
        return ClassRivalOrderResult(
            score=float(scores[valid_classes].mean()) if valid_classes.any() else float("nan"),
            per_class_score=_readonly(scores),
            comparable_pairs=_readonly(comparable),
            reference_ties=_readonly(len(left) - comparable),
            embedding_ties=_readonly(ties),
            reference=self,
            embedding=embedding,
        )


@dataclass(frozen=True)
class ClassRivalOrderResult:
    """Order preservation and its diagnostics.

    `score` is the unweighted mean of the defined source-class scores, in
    [0, 1]. Each class score is the fraction of comparable rival pairs whose
    order stays the same, with half credit for an embedding tie.
    `comparable_pairs`, `reference_ties`, and `embedding_ties` are counts per
    source class. Embedding ties count only among comparable pairs.
    """

    score: float
    per_class_score: np.ndarray
    comparable_pairs: np.ndarray
    reference_ties: np.ndarray
    embedding_ties: np.ndarray
    reference: ClassRivalRanks
    embedding: ClassRivalRanks

    @property
    def classes(self) -> np.ndarray:
        """Labels in the order used by profiles and per-class arrays."""
        return self.reference.classes

    @property
    def rank_shift(self) -> np.ndarray:
        """Embedding rank minus reference rank (positive means farther away)."""
        return self.embedding.ranks - self.reference.ranks

    @property
    def mean_absolute_rank_shift(self) -> float:
        """Mean absolute change in rank over all directed class pairs."""
        return float(np.nanmean(np.abs(self.rank_shift)))


def _sample_rows(sample_indices, n_samples: int) -> np.ndarray:
    if sample_indices is None:
        return np.arange(n_samples)
    rows = np.asarray(sample_indices)
    if rows.ndim != 1 or not rows.size or rows.dtype.kind not in "iu":
        raise ValueError("sample_indices must be a nonempty 1D array of integer row indices.")
    if np.any(rows < 0) or np.any(rows >= n_samples):
        raise ValueError("sample_indices contains an out-of-range row index.")
    rows = np.sort(rows.astype(np.intp))
    if np.any(rows[1:] == rows[:-1]):
        raise ValueError("sample_indices must not contain duplicate rows.")
    return rows


@dataclass(frozen=True)
class ClassRivalPointRanks:
    """One rival ranking per sampled point, with columns ordered by `classes`.

    The column for each point's own class is NaN. `sample_indices` maps
    rows back to the original arrays. Use the same sample in both spaces.
    """

    classes: np.ndarray
    ranks: np.ndarray
    class_counts: np.ndarray
    sample_indices: np.ndarray
    sample_labels: np.ndarray
    n_neighbors: int

    def aggregate(self, aggregation: str = "mean") -> ClassRivalRanks:
        """Pool point ranks by source class for the original class-level metric."""
        if aggregation not in ("mean", "median"):
            raise ValueError("aggregation must be 'mean' or 'median'.")
        reduce = np.mean if aggregation == "mean" else np.median
        ranks = np.stack([
            reduce(self.ranks[self.sample_labels == label], axis=0)
            for label in self.classes
        ])
        return ClassRivalRanks(
            self.classes, _readonly(ranks), self.class_counts, self.sample_indices,
            self.sample_labels, self.n_neighbors, aggregation,
        )

    def compare(
        self, embedding: ClassRivalPointRanks, *, tie_tolerance: float = 1e-9
    ) -> ClassRivalPointOrderResult:
        """Compare rival pairs within each point before averaging by class."""
        if not isinstance(embedding, ClassRivalPointRanks):
            raise TypeError("embedding must be a ClassRivalPointRanks profile.")
        if (
            not np.array_equal(self.classes, embedding.classes)
            or not np.array_equal(self.sample_indices, embedding.sample_indices)
            or not np.array_equal(self.sample_labels, embedding.sample_labels)
        ):
            raise ValueError("Compare profiles with the same sampled rows and labels.")
        if self.n_neighbors != embedding.n_neighbors:
            raise ValueError("Compare profiles with the same n_neighbors.")
        if (
            not isinstance(tie_tolerance, Real)
            or isinstance(tie_tolerance, (bool, np.bool_))
            or not np.isfinite(tie_tolerance)
            or tie_tolerance < 0
        ):
            raise ValueError("tie_tolerance must be finite and nonnegative.")

        codes = np.searchsorted(self.classes, self.sample_labels)
        points = np.full(len(codes), np.nan)
        counts = np.zeros(len(codes), dtype=np.intp)
        per_class = np.full(len(self.classes), np.nan)
        left, right = np.triu_indices(len(self.classes) - 1, k=1)
        columns = np.arange(len(self.classes))
        # Limit temporary pair matrices independently of the sample size.
        batch_size = max(1, 262_144 // len(left))
        for c in columns:
            rows = np.flatnonzero(codes == c)
            rivals = columns[columns != c]
            a, b = rivals[left], rivals[right]
            for start in range(0, len(rows), batch_size):
                idx = rows[start:start + batch_size]
                sub = idx[:, None]
                ref = self.ranks[sub, a] - self.ranks[sub, b]
                low = embedding.ranks[sub, a] - embedding.ranks[sub, b]
                valid = np.abs(ref) > tie_tolerance
                tied = np.abs(low) <= tie_tolerance
                counts[idx] = valid.sum(axis=1)
                correct = (valid & ~tied & (np.sign(ref) == np.sign(low))).sum(axis=1)
                credit = correct + .5 * (valid & tied).sum(axis=1)
                keep = counts[idx] > 0
                points[idx[keep]] = credit[keep] / counts[idx[keep]]
            defined = rows[counts[rows] > 0]
            if len(defined):
                per_class[c] = points[defined].mean()
        defined = np.isfinite(per_class)
        return ClassRivalPointOrderResult(
            float(per_class[defined].mean()) if defined.any() else float("nan"),
            _readonly(per_class), _readonly(points), _readonly(counts), self, embedding,
        )


@dataclass(frozen=True)
class ClassRivalPointOrderResult:
    """Pointwise rival-order agreement and diagnostics.

    `per_point_score` and `comparable_pairs` align with `reference.sample_indices`.
    Scores for points with no comparable pairs are NaN and are excluded from
    their class mean. `per_class_score` aligns with `classes`; `score` weights
    each class with a defined score equally.
    """

    score: float
    per_class_score: np.ndarray
    per_point_score: np.ndarray
    comparable_pairs: np.ndarray
    reference: ClassRivalPointRanks
    embedding: ClassRivalPointRanks

    @property
    def classes(self) -> np.ndarray:
        """Labels in the order used by the per-class scores."""
        return self.reference.classes


def class_rival_point_ranks(
    X,
    labels,
    *,
    n_neighbors: int = 5,
    sample_indices=None,
    metric: str = "euclidean",
    n_jobs: int | None = None,
) -> ClassRivalPointRanks:
    """Rank rivals per point by mean distance to their closest sampled members.

    `n_neighbors` is the number of examples *per rival class*. The sample
    serves as both queries and rival candidates. At least three classes and
    at least `n_neighbors` sampled examples per class are required.
    Dense and CSR-compatible feature arrays are supported. Searches are exact.
    """
    if not isinstance(n_neighbors, Integral) or isinstance(n_neighbors, (bool, np.bool_)) or n_neighbors < 1:
        raise ValueError("n_neighbors must be a positive integer.")
    if not isinstance(metric, str) or metric == "precomputed":
        raise ValueError("metric must name a feature-space distance, not 'precomputed'.")
    if n_jobs is not None and (
        not isinstance(n_jobs, Integral) or isinstance(n_jobs, (bool, np.bool_)) or n_jobs == 0
    ):
        raise ValueError("n_jobs must be a nonzero integer or None.")

    X = check_array(X, dtype=(np.float32, np.float64), accept_sparse="csr")
    labels = np.asarray(labels, dtype=object)
    if labels.ndim != 1 or len(labels) != X.shape[0]:
        raise ValueError("labels must be one-dimensional with one label per row.")
    if not (
        all(isinstance(label, str) for label in labels)
        or all(isinstance(label, Integral) or (isinstance(label, Real) and np.isfinite(label))
               for label in labels)
    ):
        raise ValueError("labels must be all strings or all finite real numbers.")
    classes = np.unique(labels)
    if len(classes) < 3:
        raise ValueError("At least three classes are needed to order two or more rivals.")
    rows = _sample_rows(sample_indices, len(labels))
    selected = labels[rows]
    codes = np.searchsorted(classes, selected)
    counts = np.bincount(codes, minlength=len(classes))
    short = classes[counts < n_neighbors]
    if len(short):
        raise ValueError(
            f"Each class needs at least n_neighbors={n_neighbors} sampled points; "
            f"too few for {short.tolist()}."
        )

    data = X[rows]
    distances = np.full((len(rows), len(classes)), np.inf)
    use_tree = not issparse(data) and data.shape[1] <= 3 and metric == "euclidean"
    workers = effective_n_jobs(n_jobs) if use_tree else None
    for c in range(len(classes)):
        rival = codes == c
        if use_tree:
            d = cKDTree(data[rival]).query(data[~rival], k=n_neighbors, workers=workers)[0]
        else:
            index = NearestNeighbors(
                n_neighbors=n_neighbors, algorithm="brute", metric=metric, n_jobs=n_jobs
            ).fit(data[rival])
            d = index.kneighbors(data[~rival], return_distance=True)[0]
        if not np.isfinite(d).all():
            raise ValueError("Neighbour distances must be finite; check the input scale and metric.")
        distances[~rival, c] = d.reshape(-1, n_neighbors).mean(axis=1, dtype=np.float64)

    point_ranks = rankdata(distances, method="average", axis=1)
    point_ranks[np.arange(len(rows)), codes] = np.nan
    return ClassRivalPointRanks(
        _readonly(classes), _readonly(point_ranks), _readonly(counts),
        _readonly(rows), _readonly(selected), n_neighbors,
    )


def class_rival_ranks(
    X,
    labels,
    *,
    n_neighbors: int = 5,
    sample_indices=None,
    aggregation: str = "mean",
    metric: str = "euclidean",
    n_jobs: int | None = None,
) -> ClassRivalRanks:
    """Calculate a directed class-rival rank profile.

    For each selected point, rank the other classes by mean distance to their
    nearest `n_neighbors` selected members. Then take the mean (default) or
    median rank for each ordered source–rival class pair. Use the same
    `sample_indices` as both queries and references; nothing is sampled
    implicitly. Each class in the input must be represented and have at least
    `n_neighbors` selected points. At least three classes are needed.

    Accepts dense and CSR-compatible sparse feature arrays and one-dimensional
    string or finite numeric labels. `metric` is a scikit-learn neighbour
    metric (e.g. "euclidean" or "cosine"); precomputed distances are not
    supported. Searches are exact. They operate class by class without
    retaining a full point-by-point distance matrix.
    """
    if aggregation not in ("mean", "median"):
        raise ValueError("aggregation must be 'mean' or 'median'.")
    return class_rival_point_ranks(
        X, labels, n_neighbors=n_neighbors, sample_indices=sample_indices,
        metric=metric, n_jobs=n_jobs,
    ).aggregate(aggregation)


def class_rival_order(
    X,
    embedding,
    labels,
    *,
    n_neighbors: int = 5,
    sample_indices=None,
    aggregation: str = "mean",
    input_metric: str = "euclidean",
    embedding_metric: str = "euclidean",
    n_jobs: int | None = None,
    tie_tolerance: float = 1e-9,
) -> ClassRivalOrderResult:
    """Measure preservation of average class-rival order in an embedding.

    `X`, `embedding`, and `labels` must have the same row order. Select the
    same optional sample for scoring in both spaces. This does not fit an
    embedding and does not require individual nearest neighbours to match.
    The method compares the relative order of rival classes separately for
    each source class, then gives source classes equal weight. Use
    :func:`class_rival_ranks` and `reference.compare(mapped)` to reuse the
    reference profile across multiple embedders.
    """
    options = dict(
        n_neighbors=n_neighbors, sample_indices=sample_indices,
        aggregation=aggregation, n_jobs=n_jobs,
    )
    reference = class_rival_ranks(X, labels, metric=input_metric, **options)
    mapped = class_rival_ranks(embedding, labels, metric=embedding_metric, **options)
    return reference.compare(mapped, tie_tolerance=tie_tolerance)


def class_rival_order_pointwise(
    X,
    embedding,
    labels,
    *,
    n_neighbors: int = 5,
    sample_indices=None,
    input_metric: str = "euclidean",
    embedding_metric: str = "euclidean",
    n_jobs: int | None = None,
    tie_tolerance: float = 1e-9,
) -> ClassRivalPointOrderResult:
    """Measure whether individual points keep their rival-class order.

    The arrays and labels must refer to the same points in the same order.
    Reference rank ties are excluded, and embedding ties get half credit.
    Average the scored points within each class, then average defined classes
    equally. Unlike :func:`class_rival_order`, this compares each point before
    averaging, so distinct local orders within a class can both be preserved.
    Use :func:`class_rival_point_ranks` to reuse the reference across maps.
    """
    options = dict(n_neighbors=n_neighbors, sample_indices=sample_indices, n_jobs=n_jobs)
    reference = class_rival_point_ranks(X, labels, metric=input_metric, **options)
    mapped = class_rival_point_ranks(embedding, labels, metric=embedding_metric, **options)
    return reference.compare(mapped, tie_tolerance=tie_tolerance)


@dataclass(frozen=True)
class HierarchyPreservationResult:
    """Mean adjusted Rand agreement and the separate scores at each cut."""

    score: float
    cluster_counts: tuple[int, ...]
    per_scale: tuple[float, ...]
    n_samples: int

    @property
    def scores_by_cluster_count(self) -> dict[int, float]:
        """Adjusted Rand scores keyed by the number of clusters."""
        return dict(zip(self.cluster_counts, self.per_scale))


@dataclass(frozen=True)
class HierarchyProfile:
    """Aligned dendrogram cuts that can be reused across embedding methods."""

    cluster_counts: tuple[int, ...]
    sample_indices: np.ndarray
    partitions: np.ndarray
    method: str
    input_rows: int
    collapsed: bool = False

    def compare(self, embedding: HierarchyProfile) -> HierarchyPreservationResult:
        """Score another profile of the same rows at the same resolutions."""
        if not isinstance(embedding, HierarchyProfile):
            raise TypeError("embedding must be a HierarchyProfile.")
        if (self.input_rows != embedding.input_rows or self.method != embedding.method
                or self.cluster_counts != embedding.cluster_counts
                or not np.array_equal(self.sample_indices, embedding.sample_indices)):
            raise ValueError("Profiles must use the same rows, linkage, and cluster counts.")
        if self.collapsed:
            raise ValueError("The reference has no distinct sampled positions.")
        if embedding.collapsed:
            scores = (0.0,) * len(self.cluster_counts)
        else:
            scores = tuple(float(adjusted_rand_score(a, b))
                           for a, b in zip(self.partitions.T, embedding.partitions.T))
        return HierarchyPreservationResult(float(np.mean(scores)), self.cluster_counts, scores,
                                           len(self.sample_indices))


def _hierarchy_cluster_counts(cluster_counts, n_samples: int) -> tuple[int, ...]:
    if n_samples < 3:
        raise ValueError("At least three sampled rows are needed.")
    if cluster_counts is None:
        return tuple(k for k in (8, 16, 32, 64) if k < n_samples) or (2,)
    try:
        counts = tuple(cluster_counts)
    except TypeError as exc:
        raise ValueError("cluster_counts must be a sequence of integers.") from exc
    if (not counts or any(isinstance(k, (bool, np.bool_)) or not isinstance(k, Integral)
                          or not 2 <= k < n_samples for k in counts)
            or len(set(counts)) != len(counts)):
        raise ValueError("cluster_counts must contain distinct integers from 2 to n_samples - 1.")
    return tuple(sorted(int(k) for k in counts))


def _hierarchy_partitions(X, counts, method="average"):
    # scipy linkage on sparse inputs would require densifying the feature matrix.
    # Convert only the sample-sized distance matrix to condensed form instead.
    if issparse(X):
        distances = pairwise_distances(X, metric="euclidean")
        np.fill_diagonal(distances, 0)
        distances = squareform(distances, checks=False)
    else:
        distances = pdist(X, metric="euclidean")
    if not np.any(distances):
        return np.zeros((X.shape[0], len(counts)), dtype=np.intp), True
    return cut_tree(linkage(distances, method=method), n_clusters=counts), False


def hierarchy_profile(
    X, *, cluster_counts=None, sample_indices=None, method: str = "average",
) -> HierarchyProfile:
    """Build label-free Euclidean hierarchy cuts on a matched row subset.

    By default use 8, 16, 32 and 64 clusters where possible (or two clusters
    for tiny samples). Specify `sample_indices` explicitly for large data:
    exact hierarchical clustering stores quadratic pair distances. Use the
    same feature transform as the fit and the same row identities in all
    profiles. Average linkage is the default; complete, single and Ward
    linkage are available as sensitivity checks. Tied merges follow SciPy's
    deterministic ordering of the sampled rows.
    """
    if method not in ("average", "complete", "single", "ward"):
        raise ValueError("method must be average, complete, single, or ward.")
    values = X if issparse(X) else np.asarray(X)
    if len(values.shape) != 2:
        raise ValueError("X must be a two-dimensional feature matrix.")
    n = values.shape[0]
    rows = _sample_rows(sample_indices, n)
    counts = _hierarchy_cluster_counts(cluster_counts, len(rows))
    values = check_array(values[rows], dtype=np.float64, accept_sparse="csr")
    partitions, collapsed = _hierarchy_partitions(values, counts, method)
    return HierarchyProfile(counts, _readonly(rows), _readonly(partitions), method, n, collapsed)


def hierarchy_preservation(
    X, embedding, *, cluster_counts=None, sample_indices=None, method: str = "average",
) -> HierarchyPreservationResult:
    """Measure whether nested groups survive an embedding, without class labels.

    Build separate trees on the same observations and compare corresponding
    cuts by adjusted Rand index. The unweighted mean across resolutions is
    `result.score`: one is exact agreement, zero is chance-level agreement,
    and negative values are possible. The measure does not compare merge
    heights or the relative widths of gaps. If the map is completely
    collapsed, it receives zero; a collapsed reference is undefined.
    """
    kwargs = dict(cluster_counts=cluster_counts, sample_indices=sample_indices, method=method)
    return hierarchy_profile(X, **kwargs).compare(hierarchy_profile(embedding, **kwargs))


@dataclass(frozen=True)
class FalseNeighborResult:
    """Directed false-neighbour diagnostics indexed by original row ID.

    Array rows follow anchor_indices. embedding_neighbors contains the
    original row IDs of neighbours found in the embedding. source_distances
    and false_mask describe those links. source_radii and thresholds are
    one value per anchor. Arrays are read-only.
    """

    anchor_indices: np.ndarray
    embedding_neighbors: np.ndarray
    source_distances: np.ndarray
    source_radii: np.ndarray
    thresholds: np.ndarray
    false_mask: np.ndarray

    @property
    def rate(self) -> float:
        """Fraction of evaluated links that are false; lower is better."""
        return float(self.false_mask.mean())

    @property
    def per_point_counts(self) -> np.ndarray:
        """Number of false links leaving each evaluated anchor."""
        return self.false_mask.sum(axis=1)

    @property
    def per_point_rate(self) -> np.ndarray:
        """Fraction of false links leaving each evaluated anchor."""
        return self.false_mask.mean(axis=1)


def _false_neighbour_count(value, name, n):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or not 1 <= value < n:
        raise ValueError(f"{name} must be an integer from 1 to n_samples - 1.")
    return int(value)


def _false_distance_option(value, name):
    if (isinstance(value, (bool, np.bool_)) or not isinstance(value, Real)
            or not np.isfinite(value) or value < 0):
        raise ValueError(f"{name} must be finite and nonnegative.")
    return float(value)


def _nonself_neighbors(index, X, rows, count):
    # Exact duplicate rows remain candidates. A tied query may not return itself.
    ids = index.kneighbors(X[rows], n_neighbors=count + 1, return_distance=False)
    positions = np.broadcast_to(np.arange(count + 1), ids.shape)
    keep = np.sort(np.where(ids == rows[:, None], count + 1, positions), axis=1)[:, :count]
    return np.take_along_axis(ids, keep, axis=1)


def _false_pair_distances(X, left, right, metric, params):
    """Measure selected pairs, without an all-pairs feature distance matrix."""
    if metric == "precomputed":
        return X[left, right]

    from sklearn.preprocessing import normalize

    values = np.empty(len(left), dtype=np.float64)
    step = min(8192, max(1, 1_000_000 // X.shape[1]))
    aliases = {"l2": "euclidean", "cityblock": "manhattan", "l1": "manhattan"}
    pair_metric = aliases.get(metric, metric) if isinstance(metric, str) else metric
    for start in range(0, len(left), step):
        stop = start + step
        a, b = X[left[start:stop]], X[right[start:stop]]
        if not params and pair_metric in ("euclidean", "manhattan"):
            delta = a - b
            if pair_metric == "euclidean":
                d = (np.sqrt(np.asarray(delta.multiply(delta).sum(axis=1)).ravel())
                     if issparse(delta) else np.linalg.norm(delta, axis=1))
            else:
                d = np.asarray(abs(delta).sum(axis=1)).ravel()
        elif not params and metric == "cosine":
            # sklearn pairwise cosine assigns distance 1 to distinct zero vectors.
            a, b = normalize(a), normalize(b)
            dots = a.multiply(b).sum(axis=1) if issparse(a) else np.einsum("ij,ij->i", a, b)
            d = np.clip(1 - np.asarray(dots).ravel(), 0, 2)
        elif not params and metric == "haversine":
            lat, lon = ((b - a) / 2).T
            h = np.sin(lat)**2 + np.cos(a[:, 0]) * np.cos(b[:, 0]) * np.sin(lon)**2
            d = 2 * np.arcsin(np.sqrt(np.clip(h, 0, 1)))
        else:
            # Small diagonal blocks cap work for metrics without paired kernels.
            d = np.concatenate([
                np.diag(pairwise_distances(a[j:j + 32], b[j:j + 32], metric=metric, **params))
                for j in range(0, a.shape[0], 32)
            ])
        values[start:stop] = d
    return values


def false_neighbor_rate(
    X, embedding, *, n_neighbors: int = 10, n_reference_neighbors: int | None = None,
    radius_multiplier: float = 3.0, min_source_distance: float = 0.0,
    metric="euclidean", metric_params: dict | None = None,
    embedding_metric="euclidean", sample_indices=None, n_jobs: int | None = None,
) -> FalseNeighborResult:
    """Find embedding neighbours that are unreasonably far apart in the original data.

    Each anchor contributes directed links to its n_neighbors nearest points in
    the embedding. A link is false when its source distance exceeds both the
    absolute floor min_source_distance and radius_multiplier times the anchor's
    source radius. Ties within relative tolerance 1e-12 are not false. The radius
    is the distance to its n_reference_neighbors-th non-self source neighbour
    (defaults to n_neighbors). Use multiplier zero for an absolute-only test,
    or floor zero for a scale-relative test. Class labels are not required.

    X and embedding share row identities. Dense matrices and CSR are supported
    with suitable scikit-learn neighbour metrics. Either space may have
    precomputed dense distances (metric or embedding_metric='precomputed').
    Callable metrics are accepted. Pass metric-specific source parameters via
    metric_params, e.g. V for standardized Euclidean or VI for Mahalanobis.
    The floor uses the source metric's units; haversine takes latitude, longitude
    and a floor in radians.

    sample_indices selects only which anchors contribute; all rows are still
    candidate neighbours. Results use sorted anchor indices. Distinct duplicate
    points are valid. This diagnostic detects added long links, not missing true
    neighbours, and does not form a dense distance matrix over feature rows.
    """
    X = check_array(X, dtype=np.float64, accept_sparse=False if metric == "precomputed" else "csr")
    embedding = check_array(
        embedding, dtype=np.float64, accept_sparse=False if embedding_metric == "precomputed" else "csr",
    )
    n = X.shape[0]
    if embedding.shape[0] != n:
        raise ValueError("X and embedding must have the same number of rows.")
    for data, name, distance in ((X, "X", metric), (embedding, "embedding", embedding_metric)):
        if distance == "precomputed" and (data.shape != (n, n) or np.any(data < 0)
                                           or np.any(np.diag(data) != 0)):
            raise ValueError(f"Precomputed {name} must be a nonnegative square distance matrix with zero diagonal.")
    k = _false_neighbour_count(n_neighbors, "n_neighbors", n)
    kr = k if n_reference_neighbors is None else _false_neighbour_count(
        n_reference_neighbors, "n_reference_neighbors", n,
    )
    multiplier = _false_distance_option(radius_multiplier, "radius_multiplier")
    floor = _false_distance_option(min_source_distance, "min_source_distance")
    rows = _sample_rows(sample_indices, n)
    params = {} if metric_params is None else dict(metric_params)
    for name, key in (("seuclidean", "V"), ("mahalanobis", "VI")):
        if metric == name and key not in params:
            raise ValueError(f"Supply metric_params containing {key!r} for {name!r}.")
    reference = NearestNeighbors(metric=metric, metric_params=params or None, n_jobs=n_jobs).fit(X)
    mapped = NearestNeighbors(metric=embedding_metric, n_jobs=n_jobs).fit(embedding)
    neighbors = _nonself_neighbors(mapped, embedding, rows, k)
    original = _nonself_neighbors(reference, X, rows, kr)
    radii = _false_pair_distances(X, rows, original[:, -1], metric, params)
    d = _false_pair_distances(X, np.repeat(rows, k), neighbors.ravel(), metric, params).reshape(-1, k)
    if not np.isfinite(d).all() or not np.isfinite(radii).all() or np.any(d < 0) or np.any(radii < 0):
        raise ValueError("The original metric must give finite, nonnegative distances.")
    with np.errstate(over="ignore"):
        thresholds = np.maximum(floor, multiplier * radii)
    mask = (d > thresholds[:, None]) & ~np.isclose(d, thresholds[:, None], rtol=1e-12, atol=0)
    return FalseNeighborResult(*map(_readonly, (rows, neighbors, d, radii, thresholds, mask)))
