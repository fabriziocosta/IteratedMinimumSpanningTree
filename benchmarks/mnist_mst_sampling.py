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
from webapp.backend.app.recall_refinement import refine_recall


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mnist", type=Path, help="Keras-format MNIST npz")
    parser.add_argument("--points", type=int, default=4096)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--trees", nargs="+", type=int, default=[5, 10, 100])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    raw = np.load(args.mnist)["x_train"]
    indices = np.random.default_rng(args.seed).choice(len(raw), args.points, replace=False)
    pixels = raw[indices].reshape(args.points, -1).astype(np.float32) / 255
    X = PCA(n_components=50, random_state=args.seed).fit_transform(pixels)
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
        auto_budget = model.effective_mst_sampling_budget_
        schedules = [("automatic", auto_budget)]
        if auto_budget is not None:
            schedules.insert(0, ("disabled", None))
        for schedule, budget in schedules:
            coords = model.embedding_.copy()
            start = perf_counter()
            optimize_embedding(coords, edges, ranks, n_epochs=args.epochs,
                               sampled_msts_per_epoch=budget, **optimizer_args)
            layout = perf_counter() - start
            start = perf_counter()
            refined = refine_recall(X, coords)
            row = dict(points=args.points, epochs=args.epochs, seed=args.seed, trees=trees,
                       schedule=schedule, budget=budget, edges=len(edges), graph_s=model.graph_construction_time_,
                       layout_s=layout, refine_s=perf_counter()-start,
                       recall=refined.initial_recall, refined_recall=refined.recall,
                       checkpoint=refined.checkpoint)
            rows.append(row)
            args.output.write_text(json.dumps(rows, indent=2) + "\n")
            print(json.dumps(row), flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
