"""Paired CPU pilot: compare the usual schedule with automatic sampling."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits

from imste import IteratedMinimumSpanningTreeEmbedder
from imste._optimizer import optimize_embedding
from sklearn.neighbors import NearestNeighbors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mnist", type=Path, help="Keras-format MNIST npz")
    parser.add_argument("--points", type=int, default=4096)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--trees", nargs="+", type=int, default=[5, 10, 100])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--compare-edge-mode", action="store_true")
    args = parser.parse_args()
    raw = np.load(args.mnist)["x_train"]
    indices = np.random.default_rng(args.seed).choice(len(raw), args.points, replace=False)
    pixels = raw[indices].reshape(args.points, -1).astype(np.float32) / 255
    X = PCA(n_components=50, random_state=args.seed).fit_transform(pixels)
    reference_knn = NearestNeighbors(n_neighbors=10, algorithm="brute", n_jobs=1).fit(X).kneighbors(return_distance=False)
    optimizer_args = dict(learning_rate=0.05, negative_ratio=5, lambda_rep=0.5,
                          epsilon=1e-4, margin=1.0, temperature=0.5,
                          random_state=args.seed)
    # Check both Numba paths before timing real layouts.
    tiny = np.arange(8, dtype=np.float32).reshape(4, 2)
    ed = np.array([[0,1], [1,2], [2,3], [0,2], [0,3], [1,3]])
    rr = np.array([1,1,1,2,2,3])
    for b in [None, 5]:
        optimize_embedding(tiny.copy(), ed, rr, n_epochs=2,
                           sampled_msts_per_epoch=b, **optimizer_args)
    rows = []
    for trees in args.trees:
        print(f"Building {trees} trees", flush=True)
        model = IteratedMinimumSpanningTreeEmbedder(
            n_msts=trees, n_epochs=0, device="cpu", random_state=args.seed,
        ).fit(X)
        edges, ranks = model.graph_edges_, model.graph_ranks_
        count = np.unique(ranks).size
        assert count == trees, (count, trees)
        later = model.effective_mst_edge_budget_
        if args.compare_edge_mode and later is not None:
            schedules = [("trees", model.sampled_msts_per_epoch, None), ("edges", None, later)]
            tiny_edges = np.array([[0, 1], [1, 2], [2, 3], [0, 2]])
            optimize_embedding(tiny.copy(), tiny_edges, np.array([1, 1, 1, 2]),
                               n_epochs=2, sampled_later_edges=1, **optimizer_args)
        else:
            schedules = [("automatic", None, later)]
            if later is not None:
                schedules.insert(0, ("disabled", None, None))
        for schedule, budget, later_edges in schedules:
            coords = model.embedding_.copy()
            start = perf_counter()
            phases = [0.0, 0.0]
            def record(negatives, updates):
                phases[0] += negatives
                phases[1] += updates
            optimize_embedding(coords, edges, ranks, n_epochs=args.epochs,
                               sampled_msts_per_epoch=budget, sampled_later_edges=later_edges,
                               timing_callback=record, **optimizer_args)
            layout = perf_counter() - start
            start = perf_counter()
            mapped = NearestNeighbors(n_neighbors=10, algorithm="kd_tree", n_jobs=1).fit(coords).kneighbors(return_distance=False)
            recall = float((reference_knn[:, :, None] == mapped[:, None, :]).any(axis=2).mean())
            row = dict(points=args.points, epochs=args.epochs, seed=args.seed, trees=trees,
                       schedule=schedule, budget=budget, later_edges=later_edges, edges=len(edges), graph_s=model.graph_construction_time_,
                       layout_s=layout, negative_s=phases[0], updates_s=phases[1],
                       recall_score_s=perf_counter()-start, recall=recall)
            rows.append(row)
            args.output.write_text(json.dumps(rows, indent=2) + "\n")
            print(json.dumps(row), flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
