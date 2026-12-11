"""Run each IMSTE workload in a fresh process for independent peak RSS."""

import argparse
import json
from pathlib import Path
import resource
from statistics import median
import subprocess
import sys
from time import perf_counter


def measure(kind, size, epochs, repeats):
    import numpy as np
    from scipy.sparse import csr_matrix
    from sklearn.manifold import trustworthiness
    from sklearn.neighbors import kneighbors_graph

    from imste import IteratedMinimumSpanningTreeEmbedder

    rng = np.random.default_rng(42)
    features = rng.normal(size=(size, 3 if kind == "graph" else 32))
    if kind == "sparse":
        features[rng.random(features.shape) < 0.75] = 0
        data = csr_matrix(features)
    elif kind == "graph":
        data = kneighbors_graph(features, 40, mode="distance")
    else:
        data = features

    elapsed, graph, sampling = [], [], []
    for _ in range(repeats + 1):
        model = IteratedMinimumSpanningTreeEmbedder(
            device="cpu", random_state=42, n_epochs=epochs
        )
        fit = model.fit_graph_transform if kind == "graph" else model.fit_transform
        start = perf_counter()
        embedding = fit(data)
        elapsed.append(perf_counter() - start)
        graph.append(model.graph_construction_time_)
        sampling.append(model.optimizer_negative_sampling_time_)
        if not np.isfinite(embedding).all():
            raise ValueError("Nonfinite embedding")
        del fit, model

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    sample = rng.choice(size, min(size, 1000), replace=False)
    return {
        "first_s": elapsed[0],
        "median_s": median(elapsed[1:]),
        "graph_s": median(graph[1:]),
        "sampling_s": median(sampling[1:]),
        "peak_mib": peak / (1024**2 if sys.platform == "darwin" else 1024),
        "trustworthiness": float(trustworthiness(features[sample], embedding[sample])),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", nargs="+", type=int, default=[1000])
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--worker", choices=["dense", "sparse", "graph"], help=argparse.SUPPRESS
    )
    args = parser.parse_args()
    if args.repeats < 1 or min(args.sizes) <= 40 or args.epochs < 1:
        parser.error("Need at least 41 samples, one epoch and one timed repeat")
    if args.worker:
        print(
            json.dumps(measure(args.worker, args.sizes[0], args.epochs, args.repeats))
        )
        return

    baseline = json.loads(args.baseline.read_text()) if args.baseline else {}
    results = {}
    regressions = []
    for size in args.sizes:
        for kind in ("dense", "sparse", "graph"):
            key = f"{kind}-{size}-{args.epochs}"
            row = json.loads(
                subprocess.check_output(
                    [
                        sys.executable,
                        "-m",
                        "benchmarks.cpu",
                        "--worker",
                        kind,
                        "--sizes",
                        str(size),
                        "--epochs",
                        str(args.epochs),
                        "--repeats",
                        str(args.repeats),
                    ]
                )
            )
            print(key, row, flush=True)
            results[key] = row
            if args.baseline:
                previous = baseline[key]
                for metric in ("median_s", "peak_mib"):
                    if row[metric] > 1.2 * previous[metric]:
                        regressions.append(f"{key} {metric}")
                if row["trustworthiness"] < previous["trustworthiness"] - 0.02:
                    regressions.append(f"{key} trustworthiness")
    if args.output:
        args.output.write_text(json.dumps(results, indent=2) + "\n")
    if regressions:
        raise SystemExit("Regression detected in " + ", ".join(regressions))


if __name__ == "__main__":
    main()
