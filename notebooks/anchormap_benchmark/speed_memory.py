"""Matched CPU fit timing and separate process peak RSS for the benchmark notebook."""

from __future__ import annotations

import gc
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import resource
import subprocess
import sys
import tempfile
import time


_THREAD_VARIABLES = (
    "OMP_NUM_THREADS", "NUMBA_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
    "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS",
)
_STAGE_ATTRIBUTES = {
    "graph_s": "graph_construction_time_",
    "multilevel_init_s": "multilevel_initialization_time_",
    "final_optimization_s": "final_embedding_optimization_time_",
    "gravity_s": "gravity_time_",
    "mean_shift_s": "mean_shift_total_time_",
}


def gaussian_mixture(n, dimensions=50, *, seed=0):
    """One deterministic mixture for all methods at each size; not AnchorMap's data."""
    import numpy as np

    rng = np.random.default_rng(seed)
    centers = rng.normal(0, 3, (20, dimensions)).astype("float32")
    group = rng.integers(len(centers), size=n)
    noise = rng.standard_normal((n, dimensions), dtype="float32")
    return centers[group] + noise


def _peak_rss_bytes():
    # Darwin returns bytes, Linux returns KiB. Do not guess on other platforms.
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return int(peak)
    if sys.platform.startswith("linux"):
        return int(peak) * 1024
    raise RuntimeError(f"ru_maxrss units are not configured for {sys.platform}")


def provenance():
    """Record the environment; do not confuse an installed package with checkout HEAD."""
    packages = {}
    for name in ("imste", "anchormap", "numpy", "scipy", "scikit-learn", "openTSNE",
                 "umap-learn", "pacmap", "faiss-cpu", "threadpoolctl", "numba"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    candidates = {
        "source_commit": ["git", "rev-parse", "HEAD"],
        "tracked_changes": ["git", "status", "--porcelain", "--untracked-files=no"],
    }
    result = {
        "python": sys.version.split()[0], "platform": platform.platform(),
        "cpu": platform.processor(), "logical_cpus": os.cpu_count(),
        "packages": packages,
    }
    if sys.platform == "darwin":
        candidates["mac_model"] = ["sysctl", "-n", "hw.model"]
        candidates["cpu_brand"] = ["sysctl", "-n", "machdep.cpu.brand_string"]
    for key, args in candidates.items():
        try:
            result[key] = subprocess.check_output(
                args, cwd=Path(__file__).resolve().parents[2], text=True,
                stderr=subprocess.DEVNULL, timeout=5,
            ).strip()
        except (OSError, subprocess.SubprocessError):
            result[key] = None
    return result


def _worker(params_path):
    import numpy as np
    from benchmark_common import make_estimator
    from threadpoolctl import threadpool_limits

    params = json.loads(Path(params_path).read_text())
    X = np.load(params["dataset_path"], allow_pickle=False)
    method, threads, seed = params["method"], params["threads"], params["fit_seed"]
    overrides = params.get("overrides")

    def fit():
        # Same mutable input buffer, provided independently on each fit.
        X_fit = X.copy()
        estimator = make_estimator(method, seed=seed, threads=threads, overrides=overrides)
        with threadpool_limits(limits=threads):
            started = time.perf_counter()
            Y = estimator.fit(X_fit) if method == "tsne" else estimator.fit_transform(X_fit)
            elapsed = time.perf_counter() - started
        Y = np.asarray(Y)
        if Y.shape != (len(X), 2) or not np.isfinite(Y).all():
            raise ValueError(f"Expected a finite (n, 2) embedding, got {Y.shape}")
        stages = {
            name: float(getattr(estimator, attr))
            for name, attr in _STAGE_ATTRIBUTES.items()
            if getattr(estimator, attr, None) is not None
        }
        return {"wall_s": elapsed, **stages}

    if params["mode"] == "timing":
        fit()  # one untimed warm-up on the same data, estimator recreated each fit
        repeats = []
        for repeat in range(1, params["repeats"] + 1):
            gc.collect()
            repeats.append({"repeat": repeat, **fit()})
        result = {"repeats": repeats}
    else:
        gc.collect()
        prefit = _peak_rss_bytes()
        fit()
        result = {"prefit_process_peak_rss_bytes": prefit,
                  "fit_process_peak_rss_bytes": _peak_rss_bytes()}
    Path(params["result_path"]).write_text(json.dumps(result))


def run_speed_memory(X, dataset, methods, *, seed=0, threads=1, repeats=3,
                     timeout_s=900, measure_memory=True, overrides_by_method=None):
    """Return two tidy lists: warm timing trials and one fresh-process memory trial.

    Child memory does not include the notebook or siblings, and is not summed
    across parallel processes. Current CPU-only adapters do not fork fit
    workers using separate address spaces.
    """
    import numpy as np

    if not isinstance(threads, int) or not isinstance(repeats, int) or min(threads, repeats) < 1:
        raise ValueError("threads and repeats must be positive integers")
    if timeout_s <= 0:
        raise ValueError("timeout_s must be positive")
    X = np.ascontiguousarray(X, dtype="float32")
    if X.ndim != 2 or len(X) < 3 or not np.isfinite(X).all():
        raise ValueError("Need a finite two-dimensional feature array with at least 3 points")
    timing, memory = [], []
    input_sha256 = hashlib.sha256(memoryview(X).cast("B")).hexdigest()
    root = Path(__file__).resolve().parents[2]
    env = os.environ.copy()
    for variable in _THREAD_VARIABLES:
        env[variable] = str(threads)
    env["OMP_DYNAMIC"] = "FALSE"
    env["MKL_DYNAMIC"] = "FALSE"
    env["PYTHONPATH"] = os.pathsep.join(
        [str(root), *([env["PYTHONPATH"]] if env.get("PYTHONPATH") else [])]
    )
    with tempfile.TemporaryDirectory(prefix="imste-speed-") as path:
        folder = Path(path)
        dataset_path = folder / "data.npy"
        np.save(dataset_path, X, allow_pickle=False)
        for method in methods:
            base = {"dataset": dataset, "n": len(X), "d": X.shape[1], "method": method,
                    "fit_seed": seed, "threads": threads, "input_sha256": input_sha256}
            for mode in (("timing", "memory") if measure_memory else ("timing",)):
                mode_file, out_file = folder / "worker.json", folder / "result.json"
                if out_file.exists():
                    out_file.unlink()
                mode_file.write_text(json.dumps({
                    **base, "mode": mode, "dataset_path": str(dataset_path),
                    "result_path": str(out_file), "repeats": repeats,
                    "overrides": (overrides_by_method or {}).get(method),
                }))
                rows = timing if mode == "timing" else memory
                try:
                    subprocess.run(
                        [sys.executable, str(Path(__file__).resolve()), str(mode_file)],
                        cwd=root, env=env, timeout=timeout_s, check=True,
                        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                    )
                    result = json.loads(out_file.read_text())
                    trials = result["repeats"] if mode == "timing" else [result]
                    rows.extend({**base, "status": "ok", **row} for row in trials)
                except subprocess.TimeoutExpired:
                    rows.append({**base, "status": "timeout", "error": f"Exceeded {timeout_s:g}s"})
                except subprocess.CalledProcessError as error:
                    detail = (error.stderr or error.stdout).strip()[-1600:]
                    rows.append({**base, "status": "error",
                                 "error": detail or f"Worker exited with status {error.returncode}"})
    return timing, memory


if __name__ == "__main__":
    _worker(sys.argv[1])
