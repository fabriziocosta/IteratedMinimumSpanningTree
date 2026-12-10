"""Dimensionality reduction for sparse text inputs."""
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import LinearOperator, svds

DEFAULT_PCA_DIMENSIONS = 50
MAX_PCA_DIMENSIONS = 512


def sparse_pca_scores(features, dimensions: int) -> np.ndarray:
    """Centered PCA (not uncentered LSA), without densifying the term matrix."""
    matrix = csr_matrix(features, dtype=np.float64)
    rows, columns = matrix.shape
    k = min(dimensions, rows - 1, columns)
    if k < 1:
        raise ValueError("PCA needs at least two documents and one term.")

    mean = np.asarray(matrix.mean(axis=0)).ravel()
    mean_energy = rows * (mean @ mean)
    energy = matrix.data @ matrix.data
    if energy - mean_energy <= np.finfo(float).eps * max(energy, 1.) * 16:
        return np.zeros((rows, k), dtype=np.float32)

    if k == columns:
        # ARPACK requires k < min(shape). This small all-terms case only
        # needs a dense term covariance (at most 512 x 512), not dense TF-IDF.
        covariance = (matrix.T @ matrix).toarray() - rows * np.outer(mean, mean)
        _, vectors = np.linalg.eigh(covariance)
        vectors = vectors[:, ::-1]
        scores = matrix @ vectors - mean @ vectors
    else:
        transpose = matrix.T
        centered = LinearOperator(
            (rows, columns),
            matvec=lambda v: (matrix @ v).reshape(-1) - mean @ v.reshape(-1),
            rmatvec=lambda v: (transpose @ v).reshape(-1) - mean * v.sum(),
            matmat=lambda v: matrix @ v - (mean @ v)[None, :],
            rmatmat=lambda v: transpose @ v - mean[:, None] * v.sum(axis=0)[None, :],
            dtype=np.float64,
        )
        left, values, _ = svds(centered, k=k, which="LM", random_state=0)
        order = np.argsort(values)[::-1]
        scores = left[:, order] * values[order]

    pivot = scores[np.argmax(np.abs(scores), axis=0), np.arange(k)]
    scores *= np.where(pivot < 0, -1., 1.)
    return np.asarray(scores, dtype=np.float32)
