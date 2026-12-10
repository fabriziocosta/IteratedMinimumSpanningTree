"""AnchorMap supplementary quality checks; isolated optional dependency."""

from importlib.metadata import version

import numpy as np
from threadpoolctl import threadpool_limits

# ZADU's MRRE uses 1 minus normalised error, so higher is better.
METRIC_DIRECTIONS = {
    "lcmc": "↑",
    "steadiness": "↑",
    "cohesiveness": "↑",
    "mrre_false": "↑",
    "mrre_missing": "↑",
    "kl_divergence": "↓",
    "distance_to_measure": "↓",
    "label_trustworthiness": "↑",
    "label_continuity": "↑",
}


def score_zadu(
    X, embeddings, labels=None, *, max_points=5000, sample_seed=0,
    snc_seed=0, snc_iterations=150, threads=1,
):
    """Score maps on one fixed original-space subset, reusing resources."""
    try:
        from zadu import zadu
        from zadu.engine.config import ExecutionConfig
    except ModuleNotFoundError as error:
        raise RuntimeError(
            'ZADU is optional. Install with %pip install "zadu==0.5.4" in the notebook.'
        ) from error

    if max_points < 21 or max_points > 5000:
        raise ValueError("max_points must be between 21 and 5000 for this benchmark.")
    if len(X) < 21:
        raise ValueError("At least 21 observations are required.")
    if not embeddings:
        raise ValueError("Provide at least one embedding.")
    if any(np.ndim(Y) != 2 or len(Y) != len(X) for Y in embeddings.values()):
        raise ValueError("Every embedding must have one row per input observation.")
    indices = (
        np.sort(np.random.default_rng(sample_seed).choice(len(X), max_points, replace=False))
        if len(X) > max_points else np.arange(len(X))
    )
    if labels is not None:
        labels = np.asarray(labels)
        if labels.ndim != 1 or len(labels) != len(X):
            raise ValueError("Labels must have one value per input row.")
        _, codes = np.unique(labels[indices], return_inverse=True)
        counts = np.bincount(codes)
        # The class-pair statistic assumes two observations per class.
        labels = codes if len(counts) > 1 and counts.min() >= 2 else None

    spec = [
        {"id": "lcmc", "params": {"k": 10}},
        {"id": "mrre", "params": {"k": 10}},
        {"id": "snc", "params": {"iteration": snc_iterations, "n_jobs": threads,
                                 "random_state": snc_seed}},
        {"id": "kl_div", "params": {"sigma": 0.1}},
        {"id": "dtm", "params": {"sigma": 0.1}},
    ]
    if labels is not None:
        spec.append({"id": "l_tnc", "params": {}})

    with threadpool_limits(limits=threads):
        X_eval = np.asarray(X[indices], dtype=np.float64, order="C")
        if X_eval.shape[1] > X_eval.shape[0]:
            # Lossless row-span compression: Euclidean distances are unchanged.
            u, singular, _ = np.linalg.svd(X_eval - X_eval.mean(axis=0), full_matrices=False)
            X_eval = np.ascontiguousarray(u * singular)
        scorer = zadu.ZADU(
            spec, X_eval, execution=ExecutionConfig(backend="numpy", memory_budget="2 GiB"),
        )
        rows = []
        for method, Y in embeddings.items():
            scores = scorer.measure(np.asarray(Y[indices], dtype=np.float64, order="C"), labels)
            row = {key: np.nan for key in METRIC_DIRECTIONS}
            row.update({key: float(value) for block in scores for key, value in block.items()})
            row.update(method=method, evaluation_n=len(indices), label_scores=labels is not None,
                       evaluation_seed=sample_seed, snc_seed=snc_seed, snc_iterations=snc_iterations,
                       zadu_version=version("zadu"))
            rows.append(row)
    return rows
