"""Per-map cluster membership, with the same row order as coordinates.npy."""

from __future__ import annotations

from pathlib import Path

import numpy as np

CLUSTER_COLUMN = "@imste/cluster"


def load_run_clusters(run, count):
    if not run["settings"].get("bridge_cluster_count"):
        return None
    path = Path(run["coordinate_path"]).with_name("bridge_clusters.npy")
    try:
        labels = np.load(path, allow_pickle=False, mmap_mode="r")
    except (OSError, ValueError):
        return None
    return labels if labels.shape == (count,) and labels.dtype.kind in "iu" else None


def cluster_field(labels, index):
    return {} if labels is None else {"cluster": int(labels[index]) + 1}
