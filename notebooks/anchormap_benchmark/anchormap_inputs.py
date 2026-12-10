"""Published AnchorMap inputs, isolated from the original IMSTE pilot representations."""
from __future__ import annotations

from hashlib import sha256
from pathlib import Path
import json
import os

import numpy as np

HERE = Path(__file__).resolve().parent
CATALOG = json.loads((HERE / "anchormap_catalog.json").read_text())
SPLITS = CATALOG["splits"]
ALL = tuple(name for names in SPLITS.values() for name in names)
PREFIX = "anchor__"
REBUILT_PREFIX = "anchor_rebuilt__"
# Upstream supplies some colour/bin/constructed labels. Do not report them as independent real classes.
NO_CLASS = frozenset(("mammoth", "scurve", "swissroll", "torus", "pbmc10k"))


def data_dir():
    return Path(os.environ.get("IMSTE_ANCHORMAP_DATA", HERE.parents[1] / "data/anchormap_71")).expanduser()


def input_file(name, *, rebuilt=False):
    if name not in ALL:
        raise ValueError(f"Not a published AnchorMap dataset: {name!r}")
    return data_dir() / ("regenerated" if rebuilt else "prepared") / (name + ".npz")


def input_id(name):
    if input_file(name).is_file():
        return PREFIX + name
    if os.environ.get("IMSTE_ANCHORMAP_ALLOW_REBUILT") == "1" and input_file(name, rebuilt=True).is_file():
        return REBUILT_PREFIX + name
    return None


def select(default, selection=None):
    """Keep legacy defaults; opt into a split or a comma-separated list of exact IDs."""
    if isinstance(selection, (list, tuple)):
        selection = ",".join(selection)
    selection = (os.environ.get("IMSTE_BENCH_DATASETS", "") if selection is None else selection).strip()
    if not selection:
        return tuple(default)
    datasets = []
    for part in selection.split(","):
        part = part.strip()
        if part in ("all", "ready"):
            datasets.extend(ALL if part == "all" else (name for name in ALL if input_id(name)))
        elif part in SPLITS:
            datasets.extend(SPLITS[part])
        elif part.startswith("local:"):
            key = part.split(":", 1)[1]
            if key not in {"mnist", "news20", "pbmc3k", "swissroll", "digits", "fmnist"}:
                raise ValueError(f"Unknown local IMSTE input: {key!r}")
            datasets.append(part)
        elif part in ALL:
            datasets.append(part)
        else:
            raise ValueError(f"Unknown AnchorMap dataset or split: {part!r}")
    datasets = tuple(dict.fromkeys(datasets))
    if not datasets:
        raise FileNotFoundError(f"No prepared AnchorMap files under {data_dir() / 'prepared'}.")
    missing = [name for name in datasets if not name.startswith("local:") and not input_id(name)]
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} selected AnchorMap inputs missing: {', '.join(missing)}. "
            f"Expected prepared files under {data_dir() / 'prepared'}. "
            "Check the download status, or explicitly select ready inputs with IMSTE_BENCH_DATASETS=ready."
        )
    return tuple(name.split(":", 1)[1] if name.startswith("local:") else input_id(name) for name in datasets)


def result_suffix(mode, names):
    if not any(n.startswith((PREFIX, REBUILT_PREFIX)) for n in names):
        return mode
    key = [*names, os.environ.get("IMSTE_BENCH_MAX_POINTS", "")]
    tag = sha256(json.dumps(key).encode()).hexdigest()[:10]
    return f"{mode}_anchor_{tag}"


def point_cap(default):
    value = os.environ.get("IMSTE_BENCH_MAX_POINTS", "")
    if not value:
        return default
    cap = int(value)
    if cap < 50:
        raise ValueError("IMSTE_BENCH_MAX_POINTS must be at least 50.")
    return cap


def load(name, *, rebuilt=False):
    path = input_file(name, rebuilt=rebuilt)
    with np.load(path, allow_pickle=False) as data:
        X = data["X"]
        y = data["y"] if "y" in data else None
    if X.ndim != 2 or len(X) < 2 or X.shape[1] < 1 or X.dtype.kind not in "fiu":
        raise ValueError(f"{path}: expected numeric matrix X, got {X.shape} ({X.dtype}).")
    if not np.isfinite(X).all():
        raise ValueError(f"{path}: X contains nonfinite values.")
    if y is not None and (y.shape != (len(X),) or y.dtype.kind not in "iu"):
        raise ValueError(f"{path}: y must hold one integer label per row.")
    return X, None if name in NO_CLASS else y
