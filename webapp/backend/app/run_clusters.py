"""Per-map cluster membership, with the same row order as coordinates.npy."""

from __future__ import annotations

import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

CLUSTER_COLUMN = "@imste/cluster"


def save_run_clusters(coordinate_path, labels):
    """Write atomically so readers see either a complete array or no colors."""
    target = Path(coordinate_path).with_name("bridge_clusters.npy")
    with NamedTemporaryFile(dir=target.parent, suffix=".npy", delete=False) as stream:
        pending = Path(stream.name)
        try:
            np.save(stream, np.asarray(labels, dtype=np.int32), allow_pickle=False)
            stream.flush()
            os.replace(pending, target)
        finally:
            pending.unlink(missing_ok=True)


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
