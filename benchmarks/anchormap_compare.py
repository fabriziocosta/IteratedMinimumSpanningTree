"""Paired CPU pilot on prepared, checksum-verified AnchorMap inputs."""
import argparse
import hashlib
import json
import platform
from importlib import metadata
from pathlib import Path
import subprocess
from time import perf_counter

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial.distance import pdist
from scipy.stats import spearmanr
from sklearn.manifold import trustworthiness
from sklearn.neighbors import NearestNeighbors
from threadpoolctl import threadpool_limits

# Five smallest prepared test sets (all with <= 5,500 rows); no metric-based selection.
UPSTREAM_REVISION = "4725aecff17bbcf840d619be8c2b2646c9a4ffe8"
DATASETS = ("cardio", "christine", "ionosphere", "qsar", "wdbc")
SEED = 0
K = 10
RANK_ROWS = 2500
PAIR_COUNT = 100_000
GEODESIC_SOURCES = 256
DEFAULT_IMSTE_EPOCHS = 200


def load_verified(store, manifest, name):
    record = manifest["datasets"][name]
    path = store / "prepared" / f"{name}.npz"
    with path.open("rb") as f:
        checksum = hashlib.sha256()
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            checksum.update(chunk)
        if checksum.hexdigest() != record["sha256"]:
            raise ValueError(f"Prepared input checksum failed: {name}")
        f.seek(0)
        with np.load(f, allow_pickle=False) as bundle:
            X = np.ascontiguousarray(bundle["X"], dtype=np.float32)
            labels = np.asarray(bundle["y"]) if "y" in bundle and record.get("labels") else None
    if list(X.shape) != record["shape"] or not np.isfinite(X).all():
        raise ValueError(f"Invalid feature matrix for {name}")
    return X, labels


def neighbors(X):
    model = NearestNeighbors(n_neighbors=K, algorithm="brute", n_jobs=1).fit(X)
    distances, inds = model.kneighbors()
    return distances, inds


def pair_distance(X, a, b):
    out = np.empty(len(a))
    block = max(1, min(32768, 2_000_000 // X.shape[1]))
    for i in range(0,len(a),block):
        u,v=a[i:i+block],b[i:i+block]
        out[i:i+block] = np.linalg.norm(X[u] - X[v], axis=1)
    return out


def reference(X, y):
    rng = np.random.default_rng(SEED)
    n = len(X)
    ix = np.sort(rng.choice(n,min(n,RANK_ROWS),replace=False))
    a = rng.integers(n, size=PAIR_COUNT)
    b = rng.integers(n-1, size=PAIR_COUNT)
    b += b>=a
    distances, inds = neighbors(X)
    graph = csr_matrix((np.maximum(1e-12,distances.ravel()),
                        (np.repeat(np.arange(n),K),inds.ravel())),shape=(n,n))
    sources=np.sort(rng.choice(n,min(n,GEODESIC_SOURCES),replace=False))
    geo=dijkstra(graph,directed=False,indices=sources)
    mask=np.isfinite(geo)
    mask[np.arange(len(sources)),sources]=False
    gi,gj=np.where(mask)
    coverage=len(gi)/(len(sources)*(n-1))
    classes=[] if y is None else [y==label for label in np.unique(y) if label!=-1]
    return dict(pairs=(a,b,pair_distance(X,a,b)), routes=(sources[gi],gj,geo[mask]),
        knn=inds,sample=ix,coverage=coverage,classes=classes,
        centroids=pdist([X[g].mean(axis=0) for g in classes]) if len(classes)>=3 else None)


def metrics(X,Y,ref):
    _, low = neighbors(Y)
    recall=float((ref["knn"][:,:,None]==low[:,None,:]).any(axis=2).mean())
    ix=ref["sample"]
    a,b,ambient=ref["pairs"]; u,v,geo=ref["routes"]
    centroids=ref["centroids"]
    rho=float(spearmanr(ambient,pair_distance(Y,a,b)).statistic)
    result=dict(recall=recall,lcmc=recall-K/(len(X)-1),
        trustworthiness=float(trustworthiness(X[ix],Y[ix],n_neighbors=K)),
        continuity=float(trustworthiness(Y[ix],X[ix],n_neighbors=K)),
        distance_spearman=rho,
        demap=float(spearmanr(geo,pair_distance(Y,u,v)).statistic),
        reachable=ref["coverage"],centroid_spearman=None)
    if centroids is not None:
        result["centroid_spearman"]=float(spearmanr(centroids,
            pdist([Y[g].mean(axis=0) for g in ref["classes"]])).statistic)
    return {k:(v if v is None or np.isfinite(v) else None) for k,v in result.items()}


def positive_epochs(value):
    """Parse a positive epoch count with no arbitrary upper ceiling."""
    try:
        epochs = int(value)
    except (TypeError, ValueError) as exc:
        raise argparse.ArgumentTypeError("IMSTE epochs must be a positive whole number") from exc
    if epochs < 1:
        raise argparse.ArgumentTypeError("IMSTE epochs must be a positive whole number")
    return epochs


def run(store, output, *, imste_epochs=DEFAULT_IMSTE_EPOCHS, ranked_neighbors=0, ranked_neighbor_search="reuse", ranked_neighbor_merge="sum"):
    from anchormap import AnchorMap
    from imste import IteratedMinimumSpanningTreeEmbedder
    from numba import set_num_threads
    from sklearn.decomposition import PCA
    manifest=json.loads((store/"status.json").read_text())
    if manifest.get("upstream_commit") != UPSTREAM_REVISION:
        raise ValueError(f"Expected AnchorMap input manifest from {UPSTREAM_REVISION}")
    if any(manifest["datasets"][name].get("split") != "test" or
           manifest["datasets"][name].get("state") != "ready" for name in DATASETS):
        raise ValueError("All five original test inputs must be prepared and ready")
    set_num_threads(1)
    source_revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parents[1],
                                     capture_output=True, text=True, check=False).stdout.strip() or "unknown"
    report={"imste_source_revision":source_revision,"upstream_input_revision":manifest["upstream_commit"],"seed":SEED,"thread_budget":1,
        "imste_epochs":imste_epochs,"imste_ranked_neighbors":ranked_neighbors,
        "imste_ranked_neighbor_search":ranked_neighbor_search,
        "imste_ranked_neighbor_merge":ranked_neighbor_merge,"rank_rows_cap":RANK_ROWS,"pair_count":PAIR_COUNT,"geodesic_sources_cap":GEODESIC_SOURCES,
        "platform":platform.platform(),"versions":{p:metadata.version(p) for p in
            ("numpy","scipy","scikit-learn","numba","anchormap","imste")},"datasets":{}}
    with threadpool_limits(limits=1):
        for name in DATASETS:
            X,y=load_verified(store,manifest,name)
            ref=reference(X,y)
            row={"n":len(X),"dimensions":X.shape[1],"npz_sha256":manifest["datasets"][name]["sha256"],
                 "methods":{}}
            for key,est in (
                ("imste",IteratedMinimumSpanningTreeEmbedder(device="cpu", random_state=SEED, n_epochs=imste_epochs,
                                                            ranked_neighbors=ranked_neighbors, ranked_neighbor_search=ranked_neighbor_search,
                                                            ranked_neighbor_merge=ranked_neighbor_merge)),
                ("anchormap",AnchorMap(device="cpu",n_jobs=1,random_state=SEED)),
                ("pca",PCA(n_components=2,random_state=SEED)),
            ):
                t=perf_counter()
                Y=np.asarray(est.fit_transform(X.copy()),dtype=np.float64)
                seconds=round(perf_counter()-t,3)
                if Y.shape!=(len(X),2) or not np.isfinite(Y).all():
                    raise ValueError(f"Invalid embedding: {name}, {key}")
                row["methods"][key]=metrics(X,Y,ref)|{"fit_seconds":seconds}
                if key=="imste":
                    row["methods"][key].update(
                        ranked_neighbor_graph_reused=est.ranked_neighbor_graph_reused_,
                        ranked_neighbor_edges_added=est.ranked_neighbor_edges_added_,
                        ranked_neighbor_edges_strengthened=est.ranked_neighbor_edges_strengthened_)
                print(name,key,seconds,flush=True)
            report["datasets"][name]=row
            output.parent.mkdir(parents=True,exist_ok=True)
            output.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    return report


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prepared_store",type=Path)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--imste-epochs", type=positive_epochs, default=DEFAULT_IMSTE_EPOCHS,
                        help="IMSTE optimization epochs (default: %(default)s).")
    parser.add_argument("--ranked-neighbors", type=int, default=0)
    parser.add_argument("--ranked-neighbor-search", choices=("reuse","exact"), default="reuse")
    parser.add_argument("--ranked-neighbor-merge", choices=("sum","max"), default="sum")
    options=parser.parse_args()
    run(options.prepared_store, options.output, imste_epochs=options.imste_epochs, ranked_neighbors=options.ranked_neighbors, ranked_neighbor_search=options.ranked_neighbor_search,
        ranked_neighbor_merge=options.ranked_neighbor_merge)
