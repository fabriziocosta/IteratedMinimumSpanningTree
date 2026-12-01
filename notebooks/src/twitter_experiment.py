"""Reusable helpers for the Twitter embedding experiment notebook."""

from __future__ import annotations

import time
import warnings
from contextlib import contextmanager
from typing import Any


@contextmanager
def _suppress_extmath_matmul_warnings():
    """Ignore known sklearn normalization warnings only during embedding fits."""
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=r"(divide by zero|overflow|invalid value) encountered in matmul",
            category=RuntimeWarning,
            module=r"sklearn\.utils\.extmath",
        )
        yield


def fit_umap_embedding(features: Any, settings: dict[str, Any]):
    """Fit UMAP and return coordinates, estimator, and elapsed seconds."""
    import umap

    started = time.perf_counter()
    estimator = umap.UMAP(**dict(settings))
    with _suppress_extmath_matmul_warnings():
        coordinates = estimator.fit_transform(features)
    return coordinates, estimator, time.perf_counter() - started


def fit_imste_embedding(features: Any, params: dict[str, Any], labels: Any = None):
    """Fit IMSTE and return coordinates, estimator, and elapsed seconds."""
    from imste import IteratedMinimumSpanningTreeEmbedder

    started = time.perf_counter()
    estimator = IteratedMinimumSpanningTreeEmbedder(**dict(params))
    with _suppress_extmath_matmul_warnings():
        coordinates = (
            estimator.fit_transform(features, y=labels)
            if labels is not None
            else estimator.fit_transform(features)
        )
    return coordinates, estimator, time.perf_counter() - started


def filter_tweets_and_features(
    tweet_data: Any,
    feature_matrix: Any,
    *,
    column: str,
    value: str,
):
    """Filter aligned tweet metadata and feature rows by one field value."""
    values = tweet_data[column].fillna("unknown").astype(str)
    mask = values.eq(str(value)).to_numpy()
    if mask.sum() < 2:
        raise ValueError(f"Need at least two rows for {column}={value!r}.")
    return tweet_data.loc[mask].reset_index(drop=True), feature_matrix[mask]
