"""Label-aware evaluation of an embedding, independent of how it was fitted."""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral, Real

from joblib import effective_n_jobs
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import issparse
from scipy.stats import rankdata
from sklearn.neighbors import NearestNeighbors
from sklearn.utils.validation import check_array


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
    if not isinstance(n_neighbors, Integral) or isinstance(n_neighbors, (bool, np.bool_)) or n_neighbors < 1:
        raise ValueError("n_neighbors must be a positive integer.")
    if aggregation not in ("mean", "median"):
        raise ValueError("aggregation must be 'mean' or 'median'.")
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
    reduce = np.mean if aggregation == "mean" else np.median
    ranks = np.stack([reduce(point_ranks[codes == c], axis=0) for c in range(len(classes))])
    np.fill_diagonal(ranks, np.nan)
    return ClassRivalRanks(
        classes=_readonly(classes),
        ranks=_readonly(ranks),
        class_counts=_readonly(counts),
        sample_indices=_readonly(rows),
        sample_labels=_readonly(selected),
        n_neighbors=n_neighbors,
        aggregation=aggregation,
    )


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
