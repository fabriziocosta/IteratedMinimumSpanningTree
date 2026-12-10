"""Prepare the publicly recoverable original inputs for AnchorMap's 71-set table.

This is an explicit offline-notebook preparation command, not imported by notebooks.
Run with NumPy, sklearn, pandas, Pillow, h5py and threadpoolctl installed. An unchanged
checkout of the pinned public upstream is required so its reviewed transforms are
reused. All prepared files are numeric-only NPZ; no external pickled arrays are loaded.
"""
from __future__ import annotations

import argparse
import ast
import base64
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import tempfile
import time

import numpy as np
from threadpoolctl import threadpool_limits

PIN = "4725aecff17bbcf840d619be8c2b2646c9a4ffe8"
DATA_SHA = "ac9a248f353b860bb873b88ab2c80a7a0af04c140ff260261584a4aa20cd6658"
TABLE_SHA = "4bb6b0e5bfbabff7f1ff4ff655e6e13c5c7d8a5faf55b88ca678bfc4881cb706"
FASHION = "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/"
MAMMOTH = "https://raw.githubusercontent.com/PAIR-code/understanding-umap/1ff6f3a1aa3c036b7f4153862c5d95186dddb2f4/raw_data/mammoth_3d.json"
COIL = "https://www.cs.columbia.edu/CAVE/databases/SLAM_coil-20_coil-100/coil-20/coil-20-proc.zip"
PBMC3 = "https://raw.githubusercontent.com/chanzuckerberg/cellxgene/main/example-dataset/pbmc3k.h5ad"
PRECOMPUTED = dict(
    cifar10="Exact CIFAR10-resnet50.npy matrices not published by AnchorMap; use an authenticated numeric-only NPZ export, not a pickled NPY.",
    llm_news20="Qwen3 Embedding 0.6B / 20 Newsgroups",
    st_news20="all-MiniLM-L6-v2 / 20 Newsgroups",
    llm_agnews="Qwen3 Embedding 0.6B / AG News",
    llmh_agnews="Qwen2.5-0.5B hidden states / AG News",
    llm_dbpedia="Qwen3 Embedding 0.6B / DBpedia",
    llm_banking77="Qwen3 Embedding 0.6B / Banking77",
    llm_emotion="Qwen3 Embedding 0.6B / Emotion",
    dino_cifar100="DINOv2-small / CIFAR-100",
    clip_cifar10="CLIP ViT-B/32 / CIFAR-10",
)
SYNTHETIC = set("scurve swissroll tree spheres torus blobs_density rings gauss_line hierarchy".split())


def checked_file(path, digest):
    value = path.read_bytes()
    if hashlib.sha256(value).hexdigest() != digest:
        raise ValueError(f"Unexpected upstream file hash: {path}")
    return value


def published_catalog(upstream):
    parsed = ast.parse(checked_file(upstream / "bench/landing_tables.py", TABLE_SHA))
    lists = {}
    for node in parsed.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            key = node.targets[0].id
            if key in {"CORE", "EXT", "VALX", "TEST"}:
                lists[key] = ast.literal_eval(node.value.func.value).split()
    result = {name: group for group, keys in
              {"development": ("CORE",), "validation": ("EXT", "VALX"), "test": ("TEST",)}.items()
              for key in keys for name in lists[key]}
    if len(result) != 71:
        raise ValueError("Unexpected published benchmark size")
    return result


def prepare_upstream_module(upstream, raw):
    path = upstream / "bench/data.py"
    checked_file(path, DATA_SHA)
    spec = importlib.util.spec_from_file_location("_imste_pinned_anchor_data", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.ROOT = str(raw)
    return module


def download(url, dest):
    if dest.is_file() and dest.stat().st_size > 0:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    subprocess.run(["curl", "--fail", "--silent", "--show-error", "--location", "--retry", "2",
                    "--connect-timeout", "12", "--max-time", "240", "--output", str(tmp), url], check=True)
    tmp.replace(dest)


def checked_mammoth(upstream, module, raw):
    download(MAMMOTH, raw / "mammoth_3d.json")
    X, y = module.mammoth()
    # AnchorMap's display quantizes the original coordinates, not a reduced map.
    # This is a strong independent check of point order and axes for the PAIR source.
    display = json.loads((upstream / "docs/why/hero.json").read_text())["mammoth"]
    ref = np.frombuffer(base64.b64decode(display["xyz"]), dtype="<u2").reshape(-1, 3)
    centered = X.astype(np.float64)
    centered -= centered.mean(0)
    lo, hi = np.percentile(centered, [0.2, 99.8], axis=0)
    q12 = np.clip(((centered - (lo + hi) / 2) / ((hi - lo).max() * 1.04) + .5) * 4095,
                  0, 4095).round().astype(np.uint16)
    if not np.array_equal(q12, ref):
        raise ValueError("PAIR coordinates did not match AnchorMap's published coordinates")
    return X, y


def atomic_json(path, data):
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as tmp:
        json.dump(data, tmp, indent=2, sort_keys=True)
        tmp.write("\n")
        name = tmp.name
    os.replace(name, path)


def save_numeric(path, X, y):
    X = np.ascontiguousarray(X, dtype=np.float32)
    fields = {"X": X}
    if y is not None:
        labels = np.asarray(y)
        if labels.ndim != 1 or len(labels) != len(X) or not np.issubdtype(labels.dtype, np.integer):
            raise ValueError("Invalid labels")
        fields["y"] = labels
    if X.ndim != 2 or min(X.shape) == 0 or not np.isfinite(X).all():
        raise ValueError("Invalid or nonfinite feature matrix")
    with tempfile.NamedTemporaryFile(mode="wb", dir=path.parent, delete=False) as tmp:
        np.savez(tmp, **fields)
        name = tmp.name
    os.replace(name, path)
    return list(X.shape), y is not None


def get_dataset(name, upstream, module, raw, project):
    if name == "coil20":
        download(COIL, raw / "raw/coil-20-proc.zip")
        return *module.coil20(), COIL
    if name == "mammoth":
        return *checked_mammoth(upstream, module, raw), MAMMOTH
    if name == "fmnist":
        for split in ("train", "t10k"):
            for part in ("images-idx3", "labels-idx1"):
                item = f"{split}-{part}-ubyte.gz"
                download(FASHION + item, raw / f"fashion-{item}")
        return *module.fashion_mnist(), FASHION
    if name == "pbmc3k":
        local = project / "data/pbmc3k_processed.h5ad"
        target = raw / "pbmc3k_processed.h5ad"
        if not target.exists():
            if local.is_file():
                target.symlink_to(local)
            else:
                download(PBMC3, target)
        with target.open("rb") as f:
            source_sha = hashlib.file_digest(f, "sha256").hexdigest()
        if source_sha != "0db367b991dd95809732b218539ede489abe99113807f62ebd7ccc970025fe38":
            raise ValueError("PBMC3k archive differs from the verified Scanpy 1.11.5 fixture")
        return *module.pbmc3k(), PBMC3
    if name == "news20":
        local = project / "data/20newsgroups/raw/20news-bydate_py3.pkz"
        target = raw / "sklearn/20news-bydate_py3.pkz"
        if local.is_file() and not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            target.symlink_to(local)
        return *module.news20(), "scikit-learn 20 Newsgroups archive; pinned upstream TF-IDF / SVD"
    X, y = module.LOADERS[name]()
    source = ("AnchorMap seeded synthetic generator" if name in SYNTHETIC else
              module.MNIST if name == "mnist" else module.PBMC10K if name == "pbmc10k" else
              "scikit-learn packaged digits" if name == "digits" else
              "scikit-learn / UCI Covtype" if name == "covtype50k" else
              os.environ["OPENML_PREFIX"] + " (source versions and transforms from pinned upstream)")
    return X, y, source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--project", type=Path, default=Path.cwd())
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("names", nargs="*", help="Published IDs; omit for all 71.")
    args = parser.parse_args()
    project = args.project.resolve()
    out = (args.out or project / "data/anchormap_71").resolve()
    raw = out / "downloads"
    prepared = out / "prepared"
    prepared.mkdir(parents=True, exist_ok=True)
    raw.mkdir(parents=True, exist_ok=True)
    socket.setdefaulttimeout(23)
    os.environ.setdefault("OPENML_PREFIX", "https://www.openml.org/")
    upstream = args.upstream.resolve()
    names = published_catalog(upstream)
    mod = prepare_upstream_module(upstream, raw)
    requested = args.names or [name for name in names if name not in PRECOMPUTED] + list(PRECOMPUTED)
    if unknown := set(requested) - names.keys():
        parser.error(f"not published IDs: {', '.join(sorted(unknown))}")
    status_path = out / "status.json"
    status = (json.loads(status_path.read_text()) if status_path.exists() else
              {"upstream_commit": PIN, "datasets": {name: {"split": split, "state": "pending"}
                                                    for name, split in names.items()}})
    if status.get("upstream_commit") != PIN:
        parser.error("Existing output uses a different upstream commit")
    entries = status["datasets"]
    for name in requested:
        dest = prepared / f"{name}.npz"
        info = {"split": names[name]}
        if dest.exists() and entries[name]["state"] == "ready":
            continue
        if name in PRECOMPUTED:
            message = PRECOMPUTED[name]
            if name != "cifar10":
                message = "No original numeric archive in public release; upstream bench/prep_embed.py regenerates " + message
            info.update(state="blocked", reason=message)
        else:
            entries[name] = info | {"state": "preparing"}
            atomic_json(status_path, status)
            try:
                if shutil.disk_usage(out).free < 10 * 2**30:
                    raise RuntimeError("Less than 10 GiB free; no new data written.")
                with threadpool_limits(limits=1):
                    X, y, source = get_dataset(name, upstream, mod, raw, project)
                    shape, labeled = save_numeric(dest, X, y)
                with dest.open("rb") as f:
                    digest = hashlib.file_digest(f, "sha256").hexdigest()
                info.update(state="ready", shape=shape, labels=labeled, source=source, sha256=digest)
                del X, y
            except Exception as exc:
                info.update(state="failed", reason=f"{type(exc).__name__}: {str(exc)[:500]}")
        entries[name] = info
        status["checked_at_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        atomic_json(status_path, status)
        print(name, info, flush=True)
    counts = {state: sum(info["state"] == state for info in entries.values())
              for state in sorted({info["state"] for info in entries.values()})}
    print(counts, flush=True)
    return 0 if all(entries[name]["state"] == "ready" for name in requested) else 1


if __name__ == "__main__":
    raise SystemExit(main())
