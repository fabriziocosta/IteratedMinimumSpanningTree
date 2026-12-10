"""Shared datasets, method adapters, deterministic evaluation, and artifact cache."""
from __future__ import annotations

from collections import defaultdict
from hashlib import sha256
from importlib import metadata
from pathlib import Path
import json
import os
import platform
import subprocess
from tempfile import NamedTemporaryFile

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial.distance import pdist
from scipy.stats import spearmanr
from sklearn.manifold import trustworthiness
from threadpoolctl import threadpool_limits
if __package__:
    from . import anchormap_inputs as catalog
else:
    import anchormap_inputs as catalog

select_datasets = catalog.select
result_suffix = catalog.result_suffix
point_cap = catalog.point_cap

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RESULTS = HERE / "results"
METHODS = ("imste", "anchormap", "pca", "umap", "tsne", "pacmap")
FULL_DATA = ("mnist", "news20", "pbmc3k", "swissroll")
_PACKAGES = ("numpy", "scipy", "scikit-learn", "numba", "pynndescent", "rinnd",
             "igraph", "leidenalg", "umap-learn", "openTSNE", "pacmap", "anchormap", "faiss-cpu")


def versions():
    out = {}
    for package in _PACKAGES:
        try:
            out[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            out[package] = None
    return out


def load_dataset(name, max_points=None, seed=0):
    """Return one fixed input representation; optional subsampling is seed-controlled."""
    from sklearn.datasets import fetch_20newsgroups, load_digits, make_swiss_roll
    if name.startswith(catalog.PREFIX):
        X, y = catalog.load(name.removeprefix(catalog.PREFIX))
    elif name.startswith(catalog.REBUILT_PREFIX):
        X, y = catalog.load(name.removeprefix(catalog.REBUILT_PREFIX), rebuilt=True)
    elif name == "digits":
        data = load_digits()
        X, y = data.data, data.target
    elif name in {"mnist", "fmnist"}:
        filename = {"mnist": "mnist_784_v1.npz", "fmnist": "fashion_mnist_v1.npz"}[name]
        with np.load(ROOT / "data/mnist/cache" / filename, allow_pickle=False) as f:
            X, y = f["features"].astype(np.float32), f["labels"].copy()
        if X.max() > 1:
            X /= 255
    elif name == "news20":
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.preprocessing import normalize
        data = fetch_20newsgroups(subset="all", remove=("headers", "footers", "quotes"),
                                 data_home=ROOT / "data/20newsgroups/raw", download_if_missing=False)
        T = TfidfVectorizer(max_features=20000, min_df=5, stop_words="english",
                            sublinear_tf=True).fit_transform(data.data)
        keep = np.asarray(T.sum(axis=1)).ravel() > 0
        X = normalize(TruncatedSVD(100, random_state=0).fit_transform(T[keep]))
        y = data.target[keep]
    elif name == "pbmc3k":
        import h5py
        with h5py.File(ROOT / "data/pbmc3k_processed.h5ad") as f:
            obsm, obs = f["obsm"], f["obs"]
            X = np.asarray(obsm["X_pca"] if isinstance(obsm, h5py.Group) else obsm[()]["X_pca"])
            if isinstance(obs, h5py.Group):
                lv = obs["louvain"]
                y = np.asarray(lv["codes"] if isinstance(lv, h5py.Group) else lv)
            else:
                y = np.asarray(obs[()]["louvain"])
    elif name == "swissroll":
        X, _ = make_swiss_roll(20000, noise=0.05, random_state=0)
        y = None  # Position/band labels are not classes.
    else:
        raise ValueError(f"Unknown benchmark dataset: {name}")
    if max_points is not None and max_points < len(X):
        rows = np.sort(np.random.default_rng(seed).choice(len(X), max_points, replace=False))
        X, y = X[rows], None if y is None else y[rows]
    return np.ascontiguousarray(X, dtype=np.float32), None if y is None else np.asarray(y)


def make_estimator(method, seed=0, threads=1, overrides=None):
    kw = dict(random_state=seed, **(overrides or {}))
    if method == "imste":
        from imste import IteratedMinimumSpanningTreeEmbedder
        return IteratedMinimumSpanningTreeEmbedder(device="cpu", **kw)
    if method == "anchormap":
        from anchormap import AnchorMap
        return AnchorMap(device="cpu", n_jobs=threads, **kw)
    if method == "pca":
        from sklearn.decomposition import PCA
        return PCA(n_components=2, **kw)
    if method == "umap":
        from umap import UMAP
        return UMAP(n_jobs=threads, **kw)
    if method == "tsne":
        from openTSNE import TSNE
        return TSNE(n_jobs=threads, **kw)
    if method == "pacmap":
        from pacmap import PaCMAP
        return PaCMAP(**kw)
    raise ValueError(f"Unknown embedding method: {method}")


def fit_embedding(method, X, seed=0, threads=1, overrides=None, *, return_estimator=False):
    # Numba, BLAS, and OpenMP can each maintain their own thread pools.
    from numba import config, get_num_threads, set_num_threads
    if not 1 <= threads <= config.NUMBA_NUM_THREADS:
        raise ValueError(f"threads must be between 1 and {config.NUMBA_NUM_THREADS}")
    prev = get_num_threads()
    try:
        set_num_threads(threads)
        with threadpool_limits(limits=threads):
            estimator = make_estimator(method, seed, threads, overrides)
            Y = estimator.fit(X.copy()) if method == "tsne" else estimator.fit_transform(X.copy())
    finally:
        set_num_threads(prev)
    Y = np.asarray(Y, dtype=np.float64)
    if Y.shape != (len(X), 2) or not np.isfinite(Y).all():
        raise ValueError(f"{method} did not produce a finite n-by-2 embedding")
    return (Y, estimator) if return_estimator else Y


def _git_revision():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def cached_embedding(method, X, seed=0, threads=1, overrides=None):
    """Fit once for identical inputs/configuration; store coordinates, never objects."""
    provenance = dict(method=method, seed=seed, threads=threads, overrides=overrides,
                      input_sha256=sha256(np.ascontiguousarray(X).view(np.uint8)).hexdigest(),
                      shape=X.shape, dtype=X.dtype.str, versions=versions(), git=_git_revision(),
                      architecture=platform.machine(), adapter=sha256(Path(__file__).read_bytes()).hexdigest())
    key = sha256(json.dumps(provenance, sort_keys=True).encode()).hexdigest()
    folder = RESULTS / "embeddings"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{method}-{key}.npz"
    if path.exists():
        with np.load(path, allow_pickle=False) as saved:
            return saved["embedding"]
    Y = fit_embedding(method, X, seed, threads, overrides)
    with NamedTemporaryFile(dir=folder, suffix=".npz", delete=False) as temp:
        tmp = Path(temp.name)
        try:
            np.savez_compressed(temp, embedding=Y, provenance=json.dumps(provenance, sort_keys=True))
            temp.flush()
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)
    return Y


def indices(n, limit, seed):
    if limit is None or limit >= n:
        return np.arange(n)
    return np.sort(np.random.default_rng(seed).choice(n, limit, replace=False))


def neighbors(X, queries, k, *, distances=False):
    from sklearn.neighbors import NearestNeighbors
    nn = NearestNeighbors(n_neighbors=k + 1, algorithm="brute", n_jobs=1).fit(X)
    with threadpool_limits(limits=1):
        D, I = nn.kneighbors(X[queries])
    # Explicitly remove the query row; duplicate coordinates may tie.
    chosen = np.argsort(I == queries[:, None], axis=1, kind="stable")[:, :k]
    return (np.take_along_axis(D, chosen, axis=1), np.take_along_axis(I, chosen, axis=1)) if distances else np.take_along_axis(I, chosen, axis=1)


def local_reference(X, k=10, queries=5000, rank_points=10000):
    q = indices(len(X), queries, 0)
    idx = [indices(len(X), rank_points, i) for i in range(2 if len(X) > rank_points else 1)]
    if not 0 < k < min(map(len, idx)) / 2:
        raise ValueError("k must be positive and smaller than half the rank sample")
    return q, neighbors(X, q, k), idx


def local_scores(X, Y, reference, k=10):
    q, high_knn, split = reference
    low_knn = neighbors(Y, q, k)
    recall = float(np.mean((high_knn[:, :, None] == low_knn[:, None, :]).any(axis=2)))
    with threadpool_limits(limits=1):
        return {"recall": recall, "lcmc": recall - k / (len(X) - 1),
                "trustworthiness": float(np.mean([trustworthiness(X[i], Y[i], n_neighbors=k) for i in split])),
                "continuity": float(np.mean([trustworthiness(Y[i], X[i], n_neighbors=k) for i in split]))}


def _pair_distances(X, a, b):
    d = np.empty(len(a), dtype=np.float64)
    block = max(1, min(32768, 2_000_000 // X.shape[1]))
    for j in range(0, len(a), block):
        dx = X[a[j:j + block]] - X[b[j:j + block]]
        d[j:j + block] = np.sqrt(np.einsum("ij,ij->i", dx, dx))
    return d


def global_reference(X, rank_points=10000, pairs=2000000, sources=2000, geodesic_k=10):
    out = []
    for seed in range(2 if len(X) > rank_points else 1):
        ix = indices(len(X), rank_points, seed)
        A = X[ix]
        n = len(A)
        rng = np.random.default_rng(seed)
        p = min(pairs, n * (n - 1) // 2)
        a, b = rng.integers(n, size=p), rng.integers(n - 1, size=p)
        b += b >= a  # No self-pairs.
        ds, knn = neighbors(A, np.arange(n), geodesic_k, distances=True)
        # Keep duplicate points connected with an effectively zero-length edge.
        ds = np.maximum(ds, 1e-12)
        graph = csr_matrix((ds.ravel(), (np.repeat(np.arange(n), geodesic_k), knn.ravel())),
                           shape=(n, n))
        src = indices(n, sources, seed)
        geo = dijkstra(graph, directed=False, indices=src)
        mask = np.isfinite(geo)
        mask[np.arange(len(src)), src] = False
        rows, cols = np.where(mask)
        out.append((ix, a, b, _pair_distances(A, a, b), src[rows], cols,
                    geo[mask], len(rows) / (len(src) * (n - 1))))
    return out


def global_scores(Y, reference):
    grouped = defaultdict(list)
    for ix, a, b, high, gi, gj, geo, coverage in reference:
        B = Y[ix]
        grouped["distance_spearman"].append(spearmanr(high, _pair_distances(B, a, b)).statistic)
        grouped["demap"].append(spearmanr(geo, _pair_distances(B, gi, gj)).statistic)
        grouped["reachable_fraction"].append(coverage)
    return {name: float(np.mean(values)) for name, values in grouped.items()}


def class_scores(X, Y, labels, rank_points=10000):
    from sklearn.cluster import KMeans
    from sklearn.metrics import adjusted_rand_score
    if labels is None:
        return {}
    keep = np.flatnonzero(labels != -1)
    classes = np.unique(labels[keep])
    if len(classes) < 2:
        return {}
    ix = keep[indices(len(keep), rank_points, 0)]
    with threadpool_limits(limits=1):
        assignment = KMeans(len(classes), n_init=10, random_state=0).fit_predict(Y[ix])
    # Two classes give just one centroid distance: correlation is undefined.
    centroid = float("nan")
    if len(classes) >= 3:
        centroid = float(spearmanr(
            pdist([X[labels == c].mean(axis=0) for c in classes]),
            pdist([Y[labels == c].mean(axis=0) for c in classes]),
        ).statistic)
    return {"ari": float(adjusted_rand_score(labels[ix], assignment)),
            "centroid_spearman": centroid, "classes": len(classes)}


def save_table(table, name):
    RESULTS.mkdir(parents=True, exist_ok=True)
    table.to_csv(RESULTS / f"{name}.csv", index=False)
    (RESULTS / f"{name}.json").write_text(json.dumps(
        {"git": _git_revision(), "versions": versions(), "platform": platform.platform()},
        indent=2) + "\n")
    return table
