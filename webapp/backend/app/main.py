"""FastAPI entry point for the standalone IMSTE explorer."""

from __future__ import annotations

import csv
import inspect
import json
import os
import shutil
import subprocess
import tarfile
import tempfile
import threading
import time
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import quote

import networkx as nx
import numpy as np
from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from scipy.sparse import issparse, load_npz, save_npz
from scipy.spatial import cKDTree
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile as FormFile

from imste import IteratedMinimumSpanningTreeEmbedder, __version__ as imste_version
from imste._outliers import _score_embedding
from imste._preprocessing import fit_transform_input, make_preprocessor

from .graphviz_style import graphviz_source
from .ingest import parse_upload
from .intake_preview import inspect_upload, IMAGE
from .local_refinement import refine_local_map
from .live_embedding import DEFAULT_TRANSITIONS, MAX_TRANSITIONS, LiveEmbeddings, preview_epochs
from .neighborhood_agreement import neighborhood_agreement, agreement_fractions
from .viewport_alignment import align_viewport_coordinates
from .store import Store
from .run_clusters import CLUSTER_COLUMN, cluster_field, load_run_clusters
from .run_quality import class_columns_default, evaluate_run_quality
from .text_corpus import (MAX_EXPANDED, MAX_MEMBER, MAX_MEMBERS, MAX_UPLOAD, corpus_filename,
                          read_files, read_tgz, read_zip, use_folder_labels)
from .server_control import RestartGuard, ServerControl
from .text_features import DEFAULT_PCA_DIMENSIONS, sparse_pca_scores


app = FastAPI(title="IMSTE Explorer", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
server_control = ServerControl()
app.add_middleware(RestartGuard, control=server_control)
store = Store()
_frontend_dist = Path(__file__).resolve().parents[2] / "frontend" / "dist"
if (_frontend_dist / "assets").is_dir():
    app.mount("/assets", StaticFiles(directory=_frontend_dist / "assets"), name="frontend-assets")
_trees: dict[str, cKDTree] = {}
_tree_lock = threading.Lock()
_agreement_color_lock = threading.Lock()
_agreement_color_jobs: dict[str, dict[str, Any]] = {}
_agreement_color_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="agreement-colors")
AGREEMENT_COLOR_K = 15
_run_controls: dict[str, "RunControl"] = {}
_run_controls_lock = threading.Lock()
_live_embeddings = LiveEmbeddings()
_estimator_signature = inspect.signature(IteratedMinimumSpanningTreeEmbedder)
_excluded_params = {"progress_callback", "mst_progress_callback", "input_preprocessor",
                    "embedding_snapshot_callback", "embedding_snapshot_epochs"}
_LEGACY_MULTILEVEL_OPTIONS = {"multilevel_init", "multilevel_base_size", "multilevel_reduction_ratio"}
_EXPLORER_FIT_DEFAULTS = {
    name: _estimator_signature.parameters[name].default
    for name in ("n_msts", "n_epochs", "n_levels", "negative_ratio", "device", "group_pca_init",
                 "label_strength", "neighbor_repair", "neighbor_repair_neighbors",
                 "neighbor_repair_min_mutual", "coarse_false_neighbor_weight",
                 "coarse_false_neighbor_radius_multiplier", "learning_rate", "lambda_rep",
                 "coarse_landmark_layout", "coarse_landmark_power", "coarse_landmark_fade",
                 "coarse_landmark_patch_scale", "point_false_neighbor_repair",
                 "point_false_neighbor_min_distance", "point_false_neighbor_max_samples")
}
_EXPLORER_FIT_DEFAULTS["local_refinement"] = True
_EXPLORER_FIT_DEFAULTS["n_levels"] = int(_EXPLORER_FIT_DEFAULTS["n_levels"])
# Provisional shared image recipe; the general IMSTE defaults remain unchanged.
_EXPLORER_IMAGE_FIT_DEFAULTS = {
    **_EXPLORER_FIT_DEFAULTS,
    "n_msts": 2,
    "n_levels": 1,
    "n_epochs": 2000,
    "negative_ratio": 5,
    "learning_rate": .05,
    "lambda_rep": .5,
    "group_pca_init": True,
    "coarse_landmark_layout": False,
    "point_false_neighbor_repair": False,
}


def _explorer_fit_defaults(modality=None):
    return _EXPLORER_IMAGE_FIT_DEFAULTS if modality == "image" else _EXPLORER_FIT_DEFAULTS


class RunControl:
    def __init__(self) -> None:
        self.resume_event = threading.Event()
        self.resume_event.set()
        self.cancel_event = threading.Event()


class RunCancelled(Exception):
    pass


def _run_control(run_id: str) -> RunControl:
    with _run_controls_lock:
        return _run_controls.setdefault(run_id, RunControl())


def _operation_checkpoint(
    operation_id: str,
    control: RunControl,
    stage: str,
    progress: float,
    *,
    operation: str = "run",
) -> None:
    update = store.update_preprocess if operation == "preprocess" else store.update_run
    if control.cancel_event.is_set():
        raise RunCancelled()
    if not control.resume_event.is_set():
        update(operation_id, status="paused", stage=stage, progress=progress)
        while not control.resume_event.wait(0.25):
            if control.cancel_event.is_set():
                raise RunCancelled()
        if control.cancel_event.is_set():
            raise RunCancelled()
        update(operation_id, status="running", stage=stage, progress=progress, error=None)


def _json_value(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _coordinates(run: dict[str, Any]) -> np.ndarray:
    path = Path(run["coordinate_path"])
    if not path.exists():
        raise HTTPException(409, "This run has no saved coordinates.")
    return np.load(path, mmap_mode="r")


def _xy(coordinates: np.ndarray) -> np.ndarray:
    values = np.asarray(coordinates)
    if values.shape[1] >= 2:
        return values[:, :2]
    return np.column_stack((values[:, 0], np.zeros(len(values), dtype=values.dtype)))


def _tree(run_id: str, coords: np.ndarray) -> cKDTree:
    with _tree_lock:
        if run_id not in _trees:
            _trees[run_id] = cKDTree(_xy(coords))
        return _trees[run_id]


def _graph_objects(items: list[dict[str, Any]]) -> list[nx.Graph]:
    result = []
    for item in items:
        payload = item["graph"]
        graph = nx.DiGraph() if payload.get("directed") else nx.Graph()
        for node in payload["nodes"]:
            if isinstance(node, dict):
                node_id = str(node["id"])
                graph.add_node(node_id, **{k: v for k, v in node.items() if k != "id"})
            else:
                graph.add_node(str(node))
        for edge in payload["edges"]:
            graph.add_edge(str(edge["source"]), str(edge["target"]), **{
                k: v for k, v in edge.items() if k not in {"source", "target"}
            })
        result.append(graph)
    return result


@lru_cache(maxsize=512)
def _cached_graph_preview(dataset_id: str, item_id: str) -> tuple[dict[str, Any], int, int]:
    item = store.item(dataset_id, item_id)
    if not item:
        raise HTTPException(404, "Graph not found.")
    graph = _graph_objects([item])[0]
    return _circular_graph_view(graph), graph.number_of_nodes(), graph.number_of_edges()


@lru_cache(maxsize=256)
def _cached_graph_detail(dataset_id: str, item_id: str, graph_layout: str) -> tuple[dict[str, Any], int, int]:
    item = store.item(dataset_id, item_id)
    if not item:
        raise HTTPException(404, "Graph not found.")
    graph = _graph_objects([item])[0]
    if graph.number_of_nodes() == 0:
        return {"nodes": [], "edges": []}, 0, 0
    if graph_layout != "kamada_kawai":
        raise HTTPException(400, "Graph layout must be preview, force, kamada_kawai or dot.")
    positions = nx.kamada_kawai_layout(graph)
    nodes = list(graph.nodes(data=True))
    coords = np.array([positions[node] for node, _ in nodes], dtype=float)
    span = np.maximum(coords.max(axis=0) - coords.min(axis=0), 1e-9)
    coords = (coords - coords.min(axis=0)) / span
    graph_view = {
        "directed": graph.is_directed(),
        "nodes": [{"id": str(node), "x": float(coords[i, 0]), "y": float(coords[i, 1]), "metadata": attrs}
                  for i, (node, attrs) in enumerate(nodes)],
        "edges": [
            {"source": str(source), "target": str(target), "label": str(attrs.get("label", ""))}
            for source, target, attrs in graph.edges(data=True)
        ],
    }
    return graph_view, graph.number_of_nodes(), graph.number_of_edges()


@lru_cache(maxsize=256)
def _cached_graphviz_svg(dataset_id: str, item_id: str) -> str:
    item = store.item(dataset_id, item_id)
    if not item or not item.get("graph"):
        raise HTTPException(404, "Graph not found.")
    dot = shutil.which("dot")
    if dot is None:
        raise HTTPException(503, "Graphviz dot is not available on this server.")
    try:
        graph = item["graph"]
        title = graph.get("title") or item.get("metadata", {}).get("graph_title")
        return subprocess.run(
            [dot, "-Tsvg"], input=graphviz_source(graph, title if isinstance(title, str) else None),
            encoding="utf-8", capture_output=True, check=True, timeout=30,
        ).stdout
    except subprocess.TimeoutExpired as exc:
        raise HTTPException(503, "Graphviz rendering exceeded the 30 second limit.") from exc
    except (OSError, subprocess.CalledProcessError) as exc:
        raise HTTPException(503, "Graphviz could not render this graph.") from exc


def _raw_inputs(dataset: dict[str, Any], items: list[dict[str, Any]]) -> list[Any]:
    if dataset["modality"] == "text":
        return [item["text"] for item in items]
    if dataset["modality"] == "image":
        return [str(store.datasets_dir / dataset["id"] / "assets" / item["asset_path"]) for item in items]
    return _graph_objects(items)


def _raw_image_pixels(
    paths: list[str], pixel_size: int = 28, pixel_color: str = "grayscale", progress_callback=None
) -> np.ndarray:
    """Fit any image size into a fixed canvas and flatten raw pixel intensities."""
    from PIL import Image, ImageOps

    if not 8 <= pixel_size <= 128:
        raise ValueError("Pixel canvas size must be between 8 and 128 pixels.")
    if pixel_color not in {"grayscale", "rgb"}:
        raise ValueError("Pixel color mode must be 'grayscale' or 'rgb'.")
    image_mode = "L" if pixel_color == "grayscale" else "RGB"
    pad_color = 0 if image_mode == "L" else (0, 0, 0)

    def load_pixels(path: str) -> np.ndarray:
        with Image.open(path) as source:
            # Fashion-MNIST/MNIST are already grayscale 28×28 images. Avoid
            # converting and running the resampler when the target is identical.
            if source.mode == image_mode and source.size == (pixel_size, pixel_size):
                pixels = np.array(source, dtype=np.uint8, copy=True)
            else:
                canvas = ImageOps.pad(
                    source.convert(image_mode),
                    (pixel_size, pixel_size),
                    method=Image.Resampling.LANCZOS,
                    color=pad_color,
                )
                pixels = np.asarray(canvas, dtype=np.uint8)
        return pixels.reshape(-1).astype(np.float32) / np.float32(255.0)

    if not paths:
        return np.empty((0, pixel_size * pixel_size * (3 if image_mode == "RGB" else 1)), dtype=np.float32)

    width = pixel_size * pixel_size * (3 if image_mode == "RGB" else 1)
    features = np.empty((len(paths), width), dtype=np.float32)
    workers = min(8, os.cpu_count() or 4, len(paths))
    chunk_size = 512
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="image-decode") as pool:
        for start in range(0, len(paths), chunk_size):
            end = min(start + chunk_size, len(paths))
            features[start:end] = np.asarray(list(pool.map(load_pixels, paths[start:end])))
            if progress_callback:
                progress_callback(end, len(paths))
    return features


def _save_matrix(path: Path, matrix: Any) -> None:
    if issparse(matrix):
        save_npz(path.with_suffix(".npz"), matrix.tocsr())
    else:
        np.save(path.with_suffix(".npy"), np.asarray(matrix, dtype=np.float32))


def _load_matrix(path: Path) -> Any:
    return load_npz(path) if path.suffix == ".npz" else np.load(path, mmap_mode="r")


def _vectorize_dataset(
    dataset: dict[str, Any],
    items: list[dict[str, Any]],
    options: dict[str, Any],
    report_progress,
) -> Any:
    if dataset["modality"] == "tabular":
        report_progress(0.01)
        features = np.asarray([item["vector"] for item in items], dtype=np.float32)
        normalization = options.get("normalization", "none")
        if normalization == "standard":
            from sklearn.preprocessing import StandardScaler

            features = StandardScaler(copy=False).fit_transform(features)
        elif normalization == "l2":
            from sklearn.preprocessing import normalize

            features = normalize(features, norm="l2", axis=1, copy=False)
        if dimensions := options.get("pca_dimensions", 0):
            from sklearn.decomposition import PCA

            report_progress(0.5)
            effective = min(dimensions, features.shape[0] - 1, features.shape[1])
            if effective < 1:
                raise ValueError("Tabular PCA needs at least two rows and one feature.")
            features = PCA(n_components=effective, copy=False, random_state=0).fit_transform(features)
        report_progress(0.96)
        return features
    vectorizer_options = dict(options)
    image_method = vectorizer_options.pop("method", "embeddinggemma") if dataset["modality"] == "image" else None
    image_pca = vectorizer_options.pop("pca_dimensions", 0) if dataset["modality"] == "image" else 0
    feature_end = 0.75 if image_pca else 0.96
    raw_inputs = _raw_inputs(dataset, items)
    report_progress(0.01)
    if dataset["modality"] == "text" and vectorizer_options.pop("method", "embeddinggemma") == "tfidf":
        from sklearn.feature_extraction.text import TfidfVectorizer

        vectorizer = TfidfVectorizer(
            ngram_range=(1, vectorizer_options.get("ngram_max", 2)),
            max_features=vectorizer_options.get("max_features", 60_000),
            sublinear_tf=True, dtype=np.float32,
        )
        try:
            features = vectorizer.fit_transform(raw_inputs)
        except ValueError as exc:
            if "empty vocabulary" in str(exc):
                raise ValueError("TF-IDF found no usable words. Include documents with words of at least two characters.") from exc
            raise
        if dimensions := vectorizer_options.get("pca_dimensions", 0):
            report_progress(0.5)
            features = sparse_pca_scores(features, dimensions)
        report_progress(0.96)
    elif dataset["modality"] == "image" and image_method in {"none", "pixels"}:
        pixel_size = int(vectorizer_options.pop("pixel_size", 28))
        pixel_color = str(vectorizer_options.pop("pixel_color", "grayscale"))
        def report_pixels(done: int, total: int) -> None:
            report_progress(0.01 + (feature_end - 0.01) * done / max(total, 1))
        features = _raw_image_pixels(raw_inputs, pixel_size, pixel_color, report_pixels)
    elif dataset["modality"] in {"text", "image"}:
        if dataset["modality"] == "image" and image_method != "embeddinggemma":
            raise ValueError("Image method must be 'embeddinggemma' or 'none'.")
        preprocessor = make_preprocessor(dataset["modality"], options=vectorizer_options)
        preprocessor.fit(raw_inputs)
        batch_size = int(vectorizer_options.get("batch_size", 32))
        feature_batches = []
        for start in range(0, len(raw_inputs), batch_size):
            batch = preprocessor.transform(raw_inputs[start:start + batch_size])
            feature_batches.append(np.asarray(batch, dtype=np.float32))
            done = min(start + batch_size, len(raw_inputs))
            report_progress(0.01 + (feature_end - 0.01) * done / max(len(raw_inputs), 1))
        features = np.concatenate(feature_batches, axis=0)
    else:
        preprocessor = make_preprocessor(dataset["modality"], options=vectorizer_options)
        features = fit_transform_input(preprocessor, raw_inputs)
        report_progress(0.96)
    if image_pca:
        from sklearn.decomposition import PCA

        # These dense features are newly allocated, so PCA can center them in place.
        components = min(image_pca, features.shape[0] - 1, features.shape[1])
        if components < 1:
            raise ValueError("Image PCA needs at least two images and one feature.")
        report_progress(feature_end)
        features = PCA(n_components=components, copy=False, random_state=0).fit_transform(features)
        report_progress(0.96)
    return features


def _run_preprocess(preprocess_id: str, resume_after_restart: bool = False) -> None:
    operation = store.preprocess(preprocess_id)
    if not operation:
        return
    if operation["status"] not in {"queued", "paused"} and not (resume_after_restart and operation["status"] == "running"):
        return
    control_key = f"preprocess:{preprocess_id}"
    control = _run_control(control_key)
    dataset = store.dataset(operation["dataset_id"])
    if not dataset:
        store.update_preprocess(preprocess_id, status="failed", stage="failed", error="Dataset was not found.")
        with _run_controls_lock:
            _run_controls.pop(control_key, None)
        return
    try:
        store.update_preprocess(preprocess_id, status="running", stage="processing", progress=0.01, error=None)
        def report_progress(progress: float) -> None:
            progress = min(0.98, max(0.01, progress))
            _operation_checkpoint(preprocess_id, control, "processing", progress, operation="preprocess")
            store.update_preprocess(preprocess_id, status="running", stage="processing", progress=progress)
        features = _vectorize_dataset(dataset, store.items(dataset["id"]), operation["settings"], report_progress)
        _operation_checkpoint(preprocess_id, control, "caching", 0.98, operation="preprocess")
        store.update_preprocess(preprocess_id, status="running", stage="caching", progress=0.98)
        output_dir = store.preprocess_dir(preprocess_id)
        output_path = output_dir / ("features.npz" if issparse(features) else "features.npy")
        _save_matrix(output_dir / "features", features)
        store.update_preprocess(
            preprocess_id,
            status="succeeded",
            stage="cached",
            progress=1.0,
            feature_path=str(output_path),
            error=None,
        )
    except RunCancelled:
        store.update_preprocess(preprocess_id, status="cancelled", stage="cancelled", error=None)
    except Exception as exc:
        store.update_preprocess(preprocess_id, status="failed", stage="failed", error=f"{type(exc).__name__}: {exc}")
    finally:
        if store.preprocess(preprocess_id)["status"] != "paused":
            with _run_controls_lock:
                _run_controls.pop(control_key, None)


def _run_fit(run_id: str, resume_after_restart: bool = False) -> None:
    run = store.run(run_id)
    if not run:
        return
    if run["status"] not in {"queued", "paused"} and not (resume_after_restart and run["status"] == "running"):
        return
    control = _run_control(run_id)
    dataset = store.dataset(run["dataset_id"])
    if not dataset:
        store.update_run(run_id, status="failed", stage="failed", error="Dataset was not found.")
        with _run_controls_lock:
            _run_controls.pop(run_id, None)
        return
    work_dir = store.run_dir(run_id)
    settings = run["settings"]
    local = settings.get("viewport_refit")
    preview_generation = _live_embeddings.begin(run_id)
    try:
        # Never turn a queued legacy display-only request into a full fit.
        if settings.get("decrowd_cache_only"):
            raise RunCancelled
        preprocess_id = settings.get("preprocess_id")
        preprocess = store.preprocess(preprocess_id) if preprocess_id else None
        if preprocess_id and (not preprocess or preprocess["status"] != "succeeded" or not preprocess.get("feature_path")):
            raise ValueError("Complete preprocessing before starting the IMSTE embedding.")
        feature_path = Path(preprocess["feature_path"]) if preprocess else (Path(run["feature_path"]) if run.get("feature_path") else None)
        if local:
            items = _run_rows(run, store.summaries(dataset["id"]))
            if not feature_path or not feature_path.is_file():
                source = store.run(local["source_run_id"])
                source_path = Path(source["feature_path"]) if source and source.get("feature_path") else None
                if not source_path or not source_path.is_file():
                    raise ValueError("The source map’s input features are no longer available.")
                store.update_run(run_id, status="running", stage="selecting viewport features", progress=0.02)
                _operation_checkpoint(run_id, control, "selecting viewport features", 0.02)
                # Features are ordered like the immediate parent map, not the dataset.
                features = _load_matrix(source_path)[local.get("source_rows", local["rows"])]
                feature_path = work_dir / ("features.npz" if issparse(features) else "features.npy")
                _save_matrix(work_dir / "features", features)
            else:
                features = _load_matrix(feature_path)
            store.update_run(run_id, status="running", stage="optimizing", progress=0.1, error=None, feature_path=str(feature_path))
        else:
            items = store.items(dataset["id"])
            if preprocess and feature_path and feature_path.is_file():
                features = _load_matrix(feature_path)
                store.update_run(run_id, status="running", stage="optimizing", progress=0.1, error=None, feature_path=str(feature_path))
            elif (run["status"] == "paused" or resume_after_restart) and feature_path and feature_path.is_file():
                features = _load_matrix(feature_path)
                store.update_run(run_id, status="running", stage="optimizing", progress=max(0.1, run["progress"]), error=None)
            else:
                store.update_run(run_id, status="running", stage="vectorizing", progress=0.01, error=None)
                _operation_checkpoint(run_id, control, "vectorizing", 0.01)
                def report_vectorizing(fraction: float) -> None:
                    progress = max(0.01, 0.1 * fraction)
                    _operation_checkpoint(run_id, control, "vectorizing", progress)
                    store.update_run(run_id, status="running", stage="vectorizing", progress=progress)

                features = _vectorize_dataset(dataset, items, settings.get("vectorizer", {}), report_vectorizing)
                feature_path = work_dir / ("features.npz" if issparse(features) else "features.npy")
                _save_matrix(work_dir / "features", features)
                store.update_run(run_id, status="running", stage="optimizing", progress=0.1, feature_path=str(feature_path))
        _operation_checkpoint(run_id, control, "optimizing", max(0.1, store.run(run_id)["progress"]))

        def align_local(coordinates):
            if not local or not local.get("align_to_source"):
                return coordinates
            parent = store.run(local["source_run_id"])
            if parent is None or not parent.get("coordinate_path"):
                return coordinates
            source_xy = _xy(_coordinates(parent))[local["source_rows"]]
            return align_viewport_coordinates(coordinates, source_xy)

        if local and len(local["rows"]) == 1:
            # A lone item has no spanning tree or coordinates to optimize.
            coordinates_path = work_dir / "coordinates.npy"
            np.save(coordinates_path, np.asarray(align_local(np.zeros((1, 2))), dtype=np.float32))
            store.update_run_settings(run_id, {**settings, "multilevel_level_sizes": []})
            store.update_run(run_id, status="succeeded", stage="single point", progress=1.0,
                             feature_path=str(feature_path), coordinate_path=str(coordinates_path))
            return

        estimator_options = _without_retired_passes(settings.get("estimator", {}))
        local_refinement = estimator_options.pop("local_refinement", False)
        transitions = settings.get("embedding_transitions", DEFAULT_TRANSITIONS)
        fit_end = 0.82 if local_refinement else 0.99

        def report_optimization(done: int, total: int) -> None:
            progress = 0.1 + (fit_end - 0.1) * done / max(total, 1)
            _operation_checkpoint(run_id, control, "optimizing", progress)
            store.update_run(run_id, status="running", stage="optimizing", progress=progress)

        def report_mst(done: int, total: int, detail: str) -> None:
            progress = min(0.1, 0.01 + 0.09 * done / max(total, 1))
            stage = f"building graph: {detail}"
            _operation_checkpoint(run_id, control, stage, progress)
            store.update_run(run_id, status="running", stage=stage, progress=progress)

        estimator = IteratedMinimumSpanningTreeEmbedder(**estimator_options)
        target_column = settings.get("target_column")
        y = None
        if target_column:
            y = np.asarray([item.get("metadata", {}).get(target_column) for item in items])
            if float(estimator_options.get("target_strength") or 0) > 0 or (settings.get("tuning") or {}).get("task") == "regression":
                y = y.astype(float)
        _operation_checkpoint(run_id, control, "optimizing", max(0.1, store.run(run_id)["progress"]))
        tuning = settings.get("tuning")
        if tuning:
            settings.pop("tuning_progress", None)
            store.update_run_settings(run_id, settings)
            store.update_run(run_id, status="running", stage="tuning", progress=0.1)

            def report_trial(trial: dict[str, Any]) -> None:
                completed = int(trial["trial"])
                total = int(tuning["n_samples"])
                progress = 0.1 + (min(0.9, fit_end) - 0.1) * completed / max(total, 1)
                stage = f"tuning trial {completed}/{total}"
                _operation_checkpoint(run_id, control, stage, progress)
                current_settings = dict(settings)
                current_settings["tuning_progress"] = {
                    "completed": completed,
                    "total": total,
                    "best_score": float(trial["best_score"]),
                    "best_objective": float(trial["best_objective"]),
                    "best_params": {key: _json_value(value) for key, value in trial["best_params"].items()},
                }
                store.update_run_settings(run_id, current_settings)
                store.update_run(run_id, status="running", stage=stage, progress=progress)

            search = estimator.tune(
                features,
                y,
                task=tuning["task"],
                scoring=tuning["scoring"],
                n_samples=tuning["n_samples"],
                n_initial_points=tuning["n_initial_points"],
                coverage_weight=tuning["coverage_weight"],
                trial_callback=report_trial,
                verbose=False,
            )
            _operation_checkpoint(run_id, control, "finalizing best embedding", min(0.95, fit_end))
            result_fields = {
                "task": tuning["task"],
                "scoring": search.scoring,
                "best_score": float(search.best_score),
                "best_coverage": float(search.best_coverage),
                "best_objective": float(search.best_objective),
                "best_params": {key: _json_value(value) for key, value in search.best_params.items()},
            }
            if tuning["task"] == "regression":
                result_fields.update({
                    "best_r2": float(search.best_r2),
                    "best_mae": float(search.best_mae),
                    "best_rmse": float(search.best_rmse),
                    "best_spearman": float(search.best_spearman),
                })
            else:
                result_fields["best_accuracy"] = float(search.best_accuracy)
            settings["estimator"] = {**estimator_options, **result_fields["best_params"],
                                     "local_refinement": local_refinement}
            settings["tuning_results"] = result_fields
            settings.pop("tuning_progress", None)
            store.update_run_settings(run_id, settings)
            coordinates = estimator.embedding_
        else:
            estimator_options["progress_callback"] = report_optimization
            estimator_options["mst_progress_callback"] = report_mst
            snapshots = preview_epochs(int(estimator_options.get("n_epochs", _EXPLORER_FIT_DEFAULTS["n_epochs"])), transitions)
            snapshot_steps = {epoch: i + 1 for i, epoch in enumerate(snapshots)}

            def report_snapshot(coordinates: np.ndarray, epoch: int, total: int) -> None:
                _live_embeddings.publish(run_id, preview_generation, epoch, total, align_local(coordinates),
                                         step=snapshot_steps[epoch], stage_steps=len(snapshots))
            estimator.set_params(**{
                "progress_callback": report_optimization,
                "mst_progress_callback": report_mst,
                "embedding_snapshot_callback": report_snapshot if snapshots else None,
                "embedding_snapshot_epochs": snapshots,
            })
            coordinates = estimator.fit_transform(features, y=y) if y is not None else estimator.fit_transform(features)
        if local_refinement:
            started = time.perf_counter()

            def report_local(detail: str, fraction: float) -> None:
                stage = f"local refinement: {detail}"
                progress = fit_end + (0.99 - fit_end) * fraction
                _operation_checkpoint(run_id, control, stage, progress)
                store.update_run(run_id, status="running", stage=stage, progress=progress)

            report_local("starting", 0.0)
            def report_refinement_snapshot(coordinates, epoch, total, step, stage_steps):
                _live_embeddings.publish(run_id, preview_generation, epoch, total, align_local(coordinates),
                                         stage="refinement", step=step, stage_steps=stage_steps)

            refined = refine_local_map(features, coordinates, seed=estimator.random_state, report=report_local,
                                       snapshot=report_refinement_snapshot if transitions and not tuning else None,
                                       transitions=transitions)
            settings["local_refinement_result"] = {
                "applied": refined is not None, "seconds": time.perf_counter() - started,
            }
            if refined is not None:
                coordinates = refined
        _operation_checkpoint(run_id, control, "finalizing map", max(0.1, store.run(run_id)["progress"]))
        coordinates_path = work_dir / "coordinates.npy"
        np.save(coordinates_path, np.asarray(align_local(coordinates), dtype=np.float32))
        level_sizes = getattr(estimator, "multilevel_level_sizes_", None)
        if isinstance(level_sizes, list):
            settings["multilevel_level_sizes"] = level_sizes
        store.update_run_settings(run_id, settings)
        store.update_run(
            run_id,
            status="succeeded",
            stage="complete",
            progress=1.0,
            feature_path=str(feature_path),
            coordinate_path=str(coordinates_path),
        )
        _trees.pop(run_id, None)
    except RunCancelled:
        store.update_run(run_id, status="cancelled", stage="cancelled", error=None)
    except Exception as exc:  # expose a concise job failure to the UI
        store.update_run(run_id, status="failed", stage="failed", error=f"{type(exc).__name__}: {exc}")
    finally:
        status = store.run(run_id)["status"]
        _live_embeddings.finish(run_id, preview_generation, retain=status == "succeeded")
        if status != "paused":
            with _run_controls_lock:
                _run_controls.pop(run_id, None)


def _server_summary():
    with _run_controls_lock:
        live = set(_run_controls)
    active = saved = 0
    with store.connect() as db:
        datasets = db.execute("SELECT COUNT(*) FROM datasets").fetchone()[0]
        for table, prefix in (("runs", ""), ("preprocesses", "preprocess:")):
            jobs = db.execute(f"SELECT id, status FROM {table} WHERE status IN ('queued', 'running', 'paused', 'stopping')")
            active += sum(status != "paused" or f"{prefix}{job_id}" in live for job_id, status in jobs)
        saved = db.execute("SELECT COUNT(*) FROM runs WHERE status = 'succeeded'").fetchone()[0]
    with _agreement_color_lock:
        active += sum(job["status"] == "running" for job in _agreement_color_jobs.values())
    return {"active_jobs": active, "saved_runs": saved, "datasets": datasets, "imste_version": imste_version}


@app.get("/api/server/status")
def server_status(request: Request):
    return server_control.status(request, _server_summary)


@app.post("/api/server/restart")
def restart_server(request: Request, body: dict[str, Any]):
    return server_control.restart(request, body, _server_summary)


def _clear_explorer_cache(remove_embeddings):
    try:
        result = store.clear_embedding_cache(remove_embeddings=remove_embeddings)
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc
    with _tree_lock:
        _trees.clear()
    _cached_graph_preview.cache_clear()
    _cached_graph_detail.cache_clear()
    _cached_graphviz_svg.cache_clear()
    return result


@app.post("/api/server/cache")
def clear_server_cache(request: Request, body: dict[str, Any]):
    return server_control.cleanup(request, body, _server_summary, _clear_explorer_cache)


@app.get("/api/health")
def health() -> dict[str, str]:
    try:
        import skopt  # noqa: F401
        tuning_available = "true"
    except ImportError:
        tuning_available = "false"
    return {"status": "ok", "imste_version": imste_version, "tuning_available": tuning_available, "cluster_colors_available": "true"}


@app.get("/api/graph-layouts")
def graph_layouts() -> dict[str, Any]:
    dot_available = shutil.which("dot") is not None
    return {"available": ["force", *(["dot"] if dot_available else [])]}


@app.get("/api/fit-emphasis")
def fit_emphasis() -> list[dict[str, Any]]:
    """Ordered label-free fit presets, not a promise of monotone scores."""
    # Keep the short Hierarchy preset distinct from the general fit defaults.
    # Only include controls this selector owns; never change labels or the seed.
    names = (
        "n_levels", "n_msts", "n_epochs", "learning_rate", "negative_ratio",
        "lambda_rep", "group_pca_init", "coarse_landmark_layout",
        "coarse_landmark_power", "coarse_landmark_patch_scale", "coarse_landmark_fade",
        "coarse_false_neighbor_weight", "coarse_false_neighbor_radius_multiplier",
        "point_false_neighbor_repair",
    )
    hierarchy = {**{key: _EXPLORER_FIT_DEFAULTS[key] for key in names}, "n_epochs": 30}
    local = {key: _EXPLORER_IMAGE_FIT_DEFAULTS[key] for key in names}
    return [
        {"value": 0, "label": "Hierarchy", "estimator": hierarchy},
        {"value": 25, "label": "More hierarchy", "estimator": {
            **hierarchy, "n_epochs": 300, "learning_rate": .01,
            "negative_ratio": 3, "lambda_rep": .23,
        }},
        {"value": 50, "label": "Balanced", "estimator": {
            **hierarchy, "n_epochs": 900, "n_msts": 4, "learning_rate": .02,
            "negative_ratio": 4, "lambda_rep": .35,
        }},
        {"value": 75, "label": "More local", "estimator": {
            **local, "n_epochs": 1500, "n_msts": 3, "learning_rate": .035,
            "negative_ratio": 4, "lambda_rep": .43,
        }},
        {"value": 100, "label": "Local neighbors", "estimator": local},
    ]


@app.get("/api/estimator-parameters")
def estimator_parameters(modality: str | None = None) -> list[dict[str, Any]]:
    defaults = _explorer_fit_defaults(modality)
    output = []
    for name, parameter in _estimator_signature.parameters.items():
        if name in _excluded_params or name in _LEGACY_MULTILEVEL_OPTIONS or _retired_estimator_option(name):
            continue
        default = defaults.get(name, parameter.default)
        if default is inspect.Parameter.empty:
            continue
        output.append({
            "name": name,
            "default": _json_value(default),
            "kind": (
                "json" if name == "init_coordinates" else
                type(default).__name__
            ),
        })
    output.append({"name": "local_refinement", "default": defaults["local_refinement"], "kind": "bool"})
    return output


@app.get("/api/datasets")
def list_datasets() -> list[dict[str, Any]]:
    return store.datasets()


def _saved_map_details(run: dict, modality: str) -> dict:
    """Describe recorded fit settings, never today's defaults for an old map."""
    settings = run.get("settings") or {}
    if settings.get("imported_layout") or run.get("stage") == "imported":
        return {"input_details": "", "fit_details": "Imported 2D layout"}
    vectorizer = settings.get("vectorizer") or {}
    estimator = settings.get("estimator") or {}
    method = vectorizer.get("method")
    input_parts = []
    if modality == "tabular":
        input_parts.append("Numeric features")
        normalization = vectorizer.get("normalization")
        if normalization in ("standard", "l2"):
            input_parts.append("standardized" if normalization == "standard" else "L2-normalized")
    elif modality == "graph":
        input_parts.append("NSPPK")
        for key, label in (("radius", "radius"), ("distance", "distance"), ("nbits", "bits")):
            if key in vectorizer:
                input_parts.append(f"{label} {vectorizer[key]}")
    elif modality == "image" and method in (None, "none", "pixels"):
        input_parts.append("Pixels")
        if vectorizer.get("pixel_size"):
            input_parts.append(f"{vectorizer['pixel_size']} px")
        if vectorizer.get("pixel_color"):
            input_parts.append(str(vectorizer["pixel_color"]))
    elif method == "tfidf":
        input_parts.append("TF-IDF")
    elif method == "embeddinggemma" or vectorizer.get("model_name"):
        input_parts.append(str(vectorizer.get("model_name") or "EmbeddingGemma").split("/")[-1])
    elif method:
        input_parts.append(str(method))
    if vectorizer.get("pca_dimensions"):
        input_parts.append(f"PCA {vectorizer['pca_dimensions']}D")
    fit_parts = ["IMSTE"]
    refinement = settings.get("local_refinement_result") or {}
    if refinement.get("applied") is True:
        fit_parts[0] = "IMSTE + local refinement"
    elif refinement.get("applied") is False:
        fit_parts.append("refinement skipped")
    elif estimator.get("local_refinement") is True:
        fit_parts.append("refinement requested")
    if settings.get("tuning") or settings.get("tuning_results"):
        fit_parts.append("tuned")
    for key, suffix in (("metric", ""), ("n_msts", " MSTs"), ("n_epochs", " epochs"), ("lambda_rep", " repulsion")):
        value = estimator.get(key)
        if value is not None:
            fit_parts.append(f"{value}{suffix}" if key != "lambda_rep" else f"repulsion {value}")
    target = settings.get("target_column")
    if target and ((estimator.get("label_strength") or 0) > 0 or (estimator.get("target_strength") or 0) > 0):
        fit_parts.append(f"target {target}")
    return {"input_details": " · ".join(input_parts), "fit_details": " · ".join(fit_parts)}


@app.get("/api/maps")
def saved_map_catalog():
    """Cross-dataset picker for completed full maps; retain local refits in run history."""
    entries = []
    for dataset in store.datasets():
        if dataset.get("picker_hidden"):
            continue
        for run in store.runs(dataset["id"]):
            if run["status"] != "succeeded" or not run.get("coordinate_path") or not Path(run["coordinate_path"]).is_file():
                continue
            if run["settings"].get("viewport_refit") is not None:
                continue
            entries.append({"id": run["id"], "dataset_id": dataset["id"], "dataset_name": dataset["name"],
                            "modality": dataset["modality"], "name": run.get("name") or dataset["name"],
                            "count": dataset["item_count"], "created_at": run["created_at"],
                            **_saved_map_details(run, dataset["modality"])})
    return sorted(entries, key=lambda entry: entry["created_at"], reverse=True)


@app.post("/api/intake/preview")
async def preview_intake(file: UploadFile = File(...)):
    """Inspect a chosen file without creating a dataset or fitting anything."""
    try:
        if file.size is not None and file.size > 120 * 1024**2:
            raise ValueError("File is too large to preview automatically; choose its type manually.")
        return await run_in_threadpool(inspect_upload, file.filename or "dataset", file.file)
    except (ValueError, OSError, csv.Error, UnicodeError, zipfile.BadZipFile, tarfile.TarError) as exc:
        raise HTTPException(400, f"Could not preview dataset: {exc}") from exc


@app.post("/api/datasets/image-folder")
async def upload_image_folder(request: Request):
    """Import images from browser-supplied relative paths (never server file paths)."""
    from pathlib import PurePosixPath
    try:
        length = request.headers.get("content-length")
        if length and int(length) > 120 * 1024**2 + MAX_MEMBERS * 1024:
            raise HTTPException(413, "Folder exceeds the 120 MB dataset size limit.")
        async with request.form(max_files=MAX_MEMBERS, max_fields=2) as form:
            name = form.get("name")
            files = form.getlist("files")
            if not isinstance(name, str) or not name.strip() or not files:
                raise ValueError("Choose a folder of images.")
            items = []
            total = 0
            for file in files:
                if not isinstance(file, FormFile) or file.size is None:
                    raise ValueError("Invalid image file.")
                path = PurePosixPath(file.filename or "")
                if path.is_absolute() or ".." in path.parts or path.suffix.lower() not in IMAGE:
                    continue
                total += file.size
                if total > 120 * 1024**2:
                    raise ValueError("Folder exceeds the 120 MB dataset size limit.")
                meta = {"label": path.parent.name} if path.parent.name and form.get("folder_labels") == "true" else {}
                items.append({"id": str(path.with_suffix("")), "asset_path": str(path), "asset_bytes": (await file.read()).hex(), "metadata": meta})
            if not items:
                raise ValueError("No supported images found.")
            return await run_in_threadpool(store.create_dataset, name.strip(), "image", items)
    except ValueError as exc:
        raise HTTPException(400, f"Could not read image folder: {exc}") from exc


@app.post("/api/datasets/picker-visibility")
def update_dataset_picker_visibility(request: Request, body: dict[str, Any]):
    server_control.authorize(request, write=True)
    ids, hidden = body.get("dataset_ids"), body.get("hidden")
    if (not isinstance(ids, list) or not all(isinstance(i, str) for i in ids)
            or type(hidden) is not bool):
        raise HTTPException(400, "Choose datasets and whether to hide them from the picker.")
    store.set_dataset_picker_hidden(ids, hidden)
    return store.datasets()


def _save_text_corpus(name, result, folder_labels):
    items, warnings = result
    if folder_labels:
        use_folder_labels(items)
    return {**store.create_dataset(name, "text", items),
            "warnings": warnings[:10], "warning_count": len(warnings)}


@app.post("/api/datasets/text-folder")
async def upload_text_folder(request: Request) -> dict[str, Any]:
    """Preserve browser-supplied relative paths without using server filesystem paths."""
    try:
        length = request.headers.get("content-length")
        if length and int(length) > MAX_EXPANDED + MAX_MEMBER + MAX_MEMBERS * 1024:
            raise HTTPException(413, "Folder exceeds the 120 MB dataset size limit.")
        async with request.form(max_files=MAX_MEMBERS + 1, max_fields=2) as form:
            files = form.getlist("files")
            metadata = form.get("metadata")
            name = form.get("name")
            if (not isinstance(name, str) or not name.strip() or len(name) > 255
                    or not files or not all(isinstance(f, FormFile) and f.size is not None for f in files)
                    or (metadata is not None and not isinstance(metadata, FormFile))):
                raise ValueError("Choose a folder of text documents.")
            result = await run_in_threadpool(
                read_files, [(f.filename, f.size, f.file) for f in files], metadata.file if metadata else None,
            )
            return await run_in_threadpool(_save_text_corpus, name.strip(), result, form.get("folder_labels") == "true")
    except (ValueError, csv.Error, zipfile.BadZipFile) as exc:
        raise HTTPException(400, f"Could not read text folder: {exc}") from exc


@app.post("/api/datasets")
async def upload_dataset(
    modality: str = Form(...),
    text_column: str = Form("text"),
    id_column: str = Form("id"),
    label_column: str = Form(""),
    file: UploadFile = File(...),
    metadata: UploadFile | None = File(None),
    folder_labels: bool = Form(False),
) -> dict[str, Any]:
    if modality not in {"text", "image", "graph", "tabular"}:
        raise HTTPException(400, "Modality must be text, image, graph, or tabular.")
    filename = file.filename or "dataset"
    name = Path(filename).stem
    try:
        if modality == "text" and corpus_filename(filename):
            if filename.lower().endswith((".zip", ".tgz", ".tar.gz")):
                contents = await file.read(MAX_UPLOAD + 1)
                reader = read_zip if filename.lower().endswith(".zip") else read_tgz
                result = await run_in_threadpool(reader, contents, metadata.file if metadata else None)
                if filename.lower().endswith(".tar.gz"):
                    name = filename[:-7]
            else:
                result = await run_in_threadpool(read_files, [(filename, file.size or 0, file.file)],
                                                 metadata.file if metadata else None)
            return await run_in_threadpool(_save_text_corpus, name, result, folder_labels)
        if metadata:
            raise ValueError("A separate metadata CSV is supported with text documents, folders or archives.")
        contents = await file.read(MAX_UPLOAD + 1) if modality == "tabular" else await file.read()
        if modality == "tabular" and len(contents) > MAX_UPLOAD:
            raise HTTPException(413, "The tabular CSV exceeds the upload limit.")
        if not contents:
            raise ValueError("Uploaded file is empty.")
        items = await run_in_threadpool(parse_upload, modality, filename, contents, text_column=text_column, id_column=id_column, label_column=label_column)
        return await run_in_threadpool(store.create_dataset, name, modality, items)
    except (ValueError, csv.Error, zipfile.BadZipFile) as exc:
        raise HTTPException(400, f"Could not read dataset: {exc}") from exc


@app.post("/api/layouts/import")
async def import_layout(file: UploadFile = File(...)) -> dict[str, Any]:
    """Import a saved 2D layout without refitting its coordinates."""
    try:
        root = json.loads((await file.read()).decode("utf-8"))
        if not isinstance(root, dict) or root.get("format") != "imste-layout-v1":
            raise ValueError("Expected an imste-layout-v1 JSON document.")
        points = root.get("points")
        if not isinstance(points, list) or not points:
            raise ValueError("Layout must contain a non-empty points array.")
        graph_items = []
        point_texts = []
        coordinates = np.empty((len(points), 2), dtype=np.float64)
        seen_ids: set[str] = set()
        for index, point in enumerate(points):
            if not isinstance(point, dict):
                raise ValueError(f"Point {index + 1} must be an object.")
            item_id = str(point.get("id", ""))
            if not item_id or item_id in seen_ids:
                raise ValueError(f"Point {index + 1} has a missing or duplicate id.")
            seen_ids.add(item_id)
            try:
                coordinates[index] = [float(point["x"]), float(point["y"])]
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"Point {index + 1} must have numeric x and y coordinates.") from exc
            metadata = point.get("metadata", {})
            if not isinstance(metadata, dict):
                raise ValueError(f"Point {index + 1} metadata must be an object.")
            graph = point.get("graph")
            if not isinstance(graph, dict) or not isinstance(graph.get("nodes"), list) or not isinstance(graph.get("edges"), list):
                raise ValueError(f"Point {index + 1} must include a graph with nodes and edges arrays.")
            text = point.get("text", "")
            if not isinstance(text, str):
                raise ValueError(f"Point {index + 1} text must be a string.")
            graph_items.append({
                "id": item_id, "nodes": graph["nodes"], "edges": graph["edges"],
                "metadata": metadata, "directed": bool(graph.get("directed", False)),
                "dot": point.get("dot"),
                "title": graph.get("title") or point.get("title"),
            })
            point_texts.append(text)
        if not np.isfinite(coordinates).all():
            raise ValueError("Layout coordinates must all be finite.")
        name = str(root.get("name") or Path(file.filename or "imported-layout").stem)
        items = parse_upload("graph", "layout.json", json.dumps({"graphs": graph_items}).encode("utf-8"))
        for item, text in zip(items, point_texts):
            item["text"] = text
        dataset = store.create_dataset(name, "graph", items)
        run = store.create_run(dataset["id"], {
            "imported_layout": True,
            "source": root.get("source"),
            "coordinate_system": root.get("coordinate_system", "2D"),
        }, name)
        coordinate_path = store.run_dir(run["id"]) / "coordinates.npy"
        np.save(coordinate_path, coordinates)
        store.update_run(
            run["id"], status="succeeded", progress=1.0, stage="imported",
            coordinate_path=str(coordinate_path),
        )
        return {"dataset": store.dataset(dataset["id"]), "run": store.run(run["id"])}
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise HTTPException(400, f"Could not import layout: {exc}") from exc


@app.get("/api/datasets/{dataset_id}")
def get_dataset(dataset_id: str) -> dict[str, Any]:
    dataset = store.dataset(dataset_id)
    if not dataset:
        raise HTTPException(404, "Dataset not found.")
    return dataset


def _largest_class(counts: Counter) -> str | None:
    """Find a unique largest class; equal-size classes keep their normal order."""
    ranked = counts.most_common(2)
    if len(ranked) == 2 and ranked[0][1] > ranked[1][1]:
        return ranked[0][0]
    return None


@app.get("/api/datasets/{dataset_id}/sample")
def dataset_sample(dataset_id: str):
    if not store.dataset(dataset_id):
        raise HTTPException(404, "Dataset not found.")
    ids = store.item_ids(dataset_id)[:4]
    return source_previews(dataset_id, {"item_ids": ids}) if ids else []


@app.get("/api/datasets/{dataset_id}/categories")
def dataset_categories(dataset_id: str, column: str) -> dict[str, Any]:
    dataset = store.dataset(dataset_id)
    if not dataset:
        raise HTTPException(404, "Dataset not found.")
    if column not in dataset["metadata_columns"]:
        raise HTTPException(400, "Color column is not present in the dataset metadata.")
    counts = Counter(str(item.get("metadata", {}).get(column, "")) for item in store.summaries(dataset_id))
    return {"column": column, "categories": sorted(counts), "largest_class": _largest_class(counts)}


@app.get("/api/datasets/{dataset_id}/summary")
def dataset_summary(dataset_id: str, column: str) -> dict[str, Any]:
    """Return class counts and an unambiguous label-to-name mapping when available."""
    dataset = store.dataset(dataset_id)
    if not dataset:
        raise HTTPException(404, "Dataset not found.")
    if column not in dataset["metadata_columns"]:
        raise HTTPException(400, "Target label column is not present in the dataset metadata.")

    rows = store.summaries(dataset_id)
    counts: Counter[str] = Counter()
    names_by_column: dict[str, dict[str, set[str]]] = {
        name: defaultdict(set) for name in dataset["metadata_columns"] if name != column
    }
    for item in rows:
        metadata = item.get("metadata", {})
        raw = metadata.get(column)
        value = "(missing)" if raw is None or str(raw).strip() == "" else str(raw)
        counts[value] += 1
        if value != "(missing)":
            for name_column, mapping in names_by_column.items():
                candidate = metadata.get(name_column)
                if candidate is not None and str(candidate).strip():
                    mapping[value].add(str(candidate).strip())

    preferred_names = ("class_name", "label_name", "target_name", "category", "class", "name")
    ordered_columns = sorted(
        names_by_column,
        key=lambda name: (preferred_names.index(name.lower()) if name.lower() in preferred_names else len(preferred_names), name.lower()),
    )
    name_column = None
    class_names: dict[str, str] = {}
    for candidate_column in ordered_columns:
        mapping = names_by_column[candidate_column]
        if all(len(mapping.get(value, set())) == 1 for value in counts if value != "(missing)"):
            name_column = candidate_column
            class_names = {value: next(iter(mapping[value])) for value in counts if value != "(missing)"}
            break

    def sort_key(value: str) -> tuple[int, float | str]:
        try:
            return (0, float(value))
        except ValueError:
            return (1, value.casefold())

    classes = [
        {"value": value, "name": class_names.get(value, value), "count": counts[value]}
        for value in sorted(counts, key=sort_key)
    ]
    return {
        "total": dataset["item_count"],
        "labeled": sum(counts.values()) - counts.get("(missing)", 0),
        "class_column": column,
        "name_column": name_column,
        "classes": classes,
    }


def _validated_vectorizer(dataset: dict[str, Any], value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise HTTPException(400, "Vectorizer settings must be an object.")
    if dataset["modality"] == "text":
        method = value.get("method", "embeddinggemma")
        if method not in ("embeddinggemma", "tfidf"):
            raise HTTPException(400, "Text method must be 'embeddinggemma' or 'tfidf'.")
        if method == "tfidf":
            allowed = {"method", "ngram_max", "max_features", "pca_dimensions"}
            for key, default, low, high in (
                ("ngram_max", 2, 1, 2),
                ("max_features", 60_000, 1, 200_000),
            ):
                option = value.get(key, default)
                if type(option) is not int or not low <= option <= high:
                    raise HTTPException(400, f"TF-IDF {key} must be an integer from {low} to {high}.")
        else:
            allowed = {"method", "model_name", "batch_size", "device", "max_seq_length"}
    elif dataset["modality"] == "tabular":
        allowed = {"normalization", "pca_dimensions"}
        if value.get("normalization", "none") not in ("none", "standard", "l2"):
            raise HTTPException(400, "Tabular normalization must be none, standard, or l2.")
    elif dataset["modality"] == "image":
        allowed = {"method", "pixel_size", "pixel_color", "model_name", "batch_size", "device", "pca_dimensions"}
        if value.get("method") not in {None, "none", "pixels", "embeddinggemma"}:
            raise HTTPException(400, "Image method must be 'embeddinggemma' or 'none'.")
    else:
        if value.get("method", "nsppk") != "nsppk":
            raise HTTPException(400, "Graph embedding method must be 'nsppk'.")
        allowed = {"method", "radius", "distance", "connector", "nbits", "parallel",
                   "use_simplex_features", "simplex_feature_order"}
        for key in ("radius", "distance", "connector", "simplex_feature_order"):
            if key in value and (type(value[key]) is not int or value[key] < 0):
                raise HTTPException(400, f"NSPPK {key} must be a non-negative integer.")
        for key in ("parallel", "use_simplex_features"):
            if key in value and type(value[key]) is not bool:
                raise HTTPException(400, f"NSPPK {key} must be true or false.")
    unknown = set(value) - allowed
    if unknown:
        raise HTTPException(400, f"Unknown vectorizer settings: {sorted(unknown)}")
    if "pca_dimensions" in value:
        dimensions = value["pca_dimensions"]
        if type(dimensions) is not int or dimensions < 0:
            raise HTTPException(400, "PCA dimensions must be a non-negative integer.")
    if dataset["modality"] == "text" and "max_seq_length" in value:
        limit = value["max_seq_length"]
        if isinstance(limit, bool) or not isinstance(limit, int) or not 32 <= limit <= 8192:
            raise HTTPException(400, "Text max sequence length must be an integer from 32 to 8192.")
    result = dict(value)
    if dataset["modality"] == "graph":
        # Keep the original cache key for settings that retain the previous defaults.
        result.pop("method", None)
        if result.get("connector") == 0:
            result.pop("connector")
        if result.get("use_simplex_features"):
            result.setdefault("simplex_feature_order", 2)
        else:
            result.pop("use_simplex_features", None)
            result.pop("simplex_feature_order", None)
    return result


@app.get("/api/datasets/{dataset_id}/preprocesses")
def list_saved_preprocesses(dataset_id: str) -> list[dict[str, Any]]:
    if not store.dataset(dataset_id):
        raise HTTPException(404, "Dataset not found.")
    return store.saved_preprocesses(dataset_id)


@app.post("/api/datasets/{dataset_id}/preprocess")
def start_preprocess(
    dataset_id: str,
    background_tasks: BackgroundTasks,
    settings: dict[str, Any],
) -> dict[str, Any]:
    dataset = store.dataset(dataset_id)
    if not dataset:
        raise HTTPException(404, "Dataset not found.")
    if dataset["item_count"] < 2:
        raise HTTPException(400, "At least two items are required to preprocess a dataset.")
    vectorizer = _validated_vectorizer(dataset, settings.get("vectorizer", {}))
    if dataset["modality"] == "image":
        if vectorizer.get("method") is None:
            vectorizer["method"] = "none"
        vectorizer.setdefault("pca_dimensions", DEFAULT_PCA_DIMENSIONS if vectorizer["method"] == "embeddinggemma" else 0)
    elif vectorizer.get("method") == "tfidf":
        vectorizer.setdefault("pca_dimensions", DEFAULT_PCA_DIMENSIONS)
    if dataset["modality"] == "graph":
        vectorizer.setdefault("parallel", True)
    cached = store.find_cached_preprocess(dataset_id, vectorizer)
    if cached and cached.get("feature_path") and Path(cached["feature_path"]).is_file():
        return cached
    preprocess = store.create_preprocess(dataset_id, vectorizer)
    _run_control(f"preprocess:{preprocess['id']}")
    background_tasks.add_task(_run_preprocess, preprocess["id"])
    return preprocess


@app.get("/api/preprocesses/{preprocess_id}")
def get_preprocess(preprocess_id: str) -> dict[str, Any]:
    preprocess = store.preprocess(preprocess_id)
    if not preprocess:
        raise HTTPException(404, "Preprocessing operation not found.")
    return preprocess


@app.post("/api/preprocesses/{preprocess_id}/pause")
def pause_preprocess(preprocess_id: str) -> dict[str, Any]:
    preprocess = store.preprocess(preprocess_id)
    if not preprocess:
        raise HTTPException(404, "Preprocessing operation not found.")
    if preprocess["status"] == "paused":
        return preprocess
    if preprocess["status"] not in {"queued", "running"}:
        raise HTTPException(409, f"Cannot pause preprocessing with status {preprocess['status']}.")
    control = _run_control(f"preprocess:{preprocess_id}")
    control.resume_event.clear()
    store.update_preprocess(preprocess_id, status="paused")
    return store.preprocess(preprocess_id)


@app.post("/api/preprocesses/{preprocess_id}/resume")
def resume_preprocess(preprocess_id: str, background_tasks: BackgroundTasks) -> dict[str, Any]:
    preprocess = store.preprocess(preprocess_id)
    if not preprocess:
        raise HTTPException(404, "Preprocessing operation not found.")
    if preprocess["status"] != "paused":
        raise HTTPException(409, f"Cannot resume preprocessing with status {preprocess['status']}.")
    control_key = f"preprocess:{preprocess_id}"
    with _run_controls_lock:
        control = _run_controls.get(control_key)
        restart_worker = control is None
        if control is None:
            control = RunControl()
            _run_controls[control_key] = control
    if restart_worker:
        store.update_preprocess(preprocess_id, status="running", error=None)
        background_tasks.add_task(_run_preprocess, preprocess_id, True)
    else:
        control.resume_event.set()
        store.update_preprocess(preprocess_id, status="running", error=None)
    return store.preprocess(preprocess_id)


@app.post("/api/preprocesses/{preprocess_id}/stop")
def stop_preprocess(preprocess_id: str) -> dict[str, Any]:
    preprocess = store.preprocess(preprocess_id)
    if not preprocess:
        raise HTTPException(404, "Preprocessing operation not found.")
    if preprocess["status"] not in {"queued", "running", "paused", "stopping"}:
        raise HTTPException(409, f"Cannot stop preprocessing with status {preprocess['status']}.")
    control_key = f"preprocess:{preprocess_id}"
    with _run_controls_lock:
        control = _run_controls.get(control_key)
    if control is None:
        store.update_preprocess(preprocess_id, status="cancelled", stage="cancelled", error=None)
    else:
        control.cancel_event.set()
        control.resume_event.set()
        store.update_preprocess(preprocess_id, status="stopping", stage=preprocess["stage"])
    return store.preprocess(preprocess_id)


def _retired_estimator_option(name: str) -> bool:
    return (
        name.startswith(("gravity_", "mean_shift_", "density_compaction_"))
        or name in {
            "recall_refinement", "recall_k", "recall_steps",
            "stepwise_refinement", "intermediate_dimensions", "density_compaction", "use_n_clusters",
            "decrowd_map", "decrowd_amount",
        }
    )


def _without_retired_passes(options: dict[str, Any]) -> dict[str, Any]:
    """Ignore retired options on old maps without mutating their saved settings."""
    return {name: value for name, value in options.items() if not _retired_estimator_option(name)}


def _fit_estimator_options(supplied: Any, modality: str | None = None) -> dict[str, Any]:
    """Treat blank required numeric controls like the defaults shown in Explorer."""
    if not isinstance(supplied, dict):
        raise HTTPException(400, "IMSTE settings must be an object.")
    supplied = _without_retired_passes(supplied)
    defaults = {item["name"]: item["default"] for item in estimator_parameters(modality)}
    defaults.update({name: _estimator_signature.parameters[name].default for name in _LEGACY_MULTILEVEL_OPTIONS})
    n_levels = supplied.get("n_levels")
    if n_levels is not None and (type(n_levels) is not int or n_levels < 0):
        raise HTTPException(400, "Hierarchy levels must be Auto or a non-negative whole number.")
    unknown = set(supplied) - set(defaults)
    if unknown:
        raise HTTPException(400, f"Unknown estimator settings: {sorted(unknown)}")
    options = {**_explorer_fit_defaults(modality), **supplied}
    if "n_levels" not in supplied and _LEGACY_MULTILEVEL_OPTIONS.intersection(supplied):
        options["n_levels"] = None
    for name, value in supplied.items():
        if name == "local_refinement":
            continue
        annotation = _estimator_signature.parameters[name].annotation
        if value is None and annotation in (int, float, "int", "float"):
            options[name] = defaults[name]
    if type(options["group_pca_init"]) is not bool:
        raise HTTPException(400, "group_pca_init must be true or false.")
    if type(options["neighbor_repair"]) is not bool:
        raise HTTPException(400, "neighbor_repair must be true or false.")
    repair_k, repair_min = options["neighbor_repair_neighbors"], options["neighbor_repair_min_mutual"]
    if type(repair_k) is not int or type(repair_min) is not int or not 2 <= repair_min <= repair_k:
        raise HTTPException(400, "Minimum mutual neighbours must be between 2 and the repair neighbour count.")
    for name in ("coarse_false_neighbor_weight", "coarse_false_neighbor_radius_multiplier"):
        value = options[name]
        if type(value) not in (int, float) or not np.isfinite(value) or value < 0:
            raise HTTPException(400, f"{name} must be a finite non-negative number.")
    for name in ("coarse_landmark_layout", "point_false_neighbor_repair", "local_refinement"):
        if type(options[name]) is not bool:
            raise HTTPException(400, f"{name} must be true or false.")
    for name in ("coarse_landmark_power", "coarse_landmark_fade", "coarse_landmark_patch_scale",
                 "point_false_neighbor_min_distance"):
        value = options[name]
        if type(value) not in (int, float) or not np.isfinite(value) or value < 0:
            raise HTTPException(400, f"{name} must be a finite non-negative number.")
    if options["coarse_landmark_power"] == 0 or options["coarse_landmark_fade"] > 1:
        raise HTTPException(400, "Landmark power must be positive and landmark fade must be between 0 and 1.")
    max_repair = options["point_false_neighbor_max_samples"]
    if type(max_repair) is not int or max_repair < 0:
        raise HTTPException(400, "Point repair sample limit must be a nonnegative whole number.")
    epochs = options["n_epochs"]
    if type(epochs) is not int or epochs < 0:
        raise HTTPException(400, "n_epochs must be an integer greater than or equal to 0.")
    return options


@app.post("/api/datasets/{dataset_id}/runs")
def create_run(
    dataset_id: str,
    background_tasks: BackgroundTasks,
    settings: dict[str, Any],
) -> dict[str, Any]:
    if settings.get("decrowd_cache_only") is True:
        raise HTTPException(410, "This display adjustment was removed. Refresh Explorer.")
    dataset = store.dataset(dataset_id)
    if not dataset:
        raise HTTPException(404, "Dataset not found.")
    if len(store.items(dataset_id)) < 2:
        raise HTTPException(400, "At least two items are required to fit IMSTE.")
    transitions = settings.get("embedding_transitions", DEFAULT_TRANSITIONS)
    if type(transitions) is not int or not 0 <= transitions <= MAX_TRANSITIONS:
        raise HTTPException(400, "Embedding transitions must be an integer from 0 to 8.")
    vectorizer_options = _validated_vectorizer(dataset, settings.get("vectorizer", {}))
    estimator_options = _fit_estimator_options(settings.get("estimator", {}), dataset["modality"])
    target_column = settings.get("target_column")
    label_strength = float(estimator_options.get("label_strength") or 0)
    target_strength = float(estimator_options.get("target_strength") or 0)
    if (label_strength > 0 or target_strength > 0) and not target_column:
        raise HTTPException(400, "Choose a metadata column when label_strength or target_strength is positive.")
    if target_column and target_column not in dataset["metadata_columns"]:
        raise HTTPException(400, "Selected target column is not present in the dataset metadata.")
    if target_column:
        target_values = [item.get("metadata", {}).get(target_column) for item in store.items(dataset_id)]
        if any(value is None for value in target_values):
            raise HTTPException(400, "Selected metadata column must have a value for every item.")
        if target_strength > 0:
            try:
                target_values = [float(value) for value in target_values]
            except (TypeError, ValueError) as exc:
                raise HTTPException(400, "target_strength requires a numeric metadata column.") from exc
    tuning = settings.get("tuning")
    if tuning:
        try:
            import skopt  # noqa: F401
        except ImportError as exc:
            raise HTTPException(501, "IMSTE tuning requires scikit-optimize. Install the app dependencies and restart the Explorer.") from exc
        if not isinstance(tuning, dict):
            raise HTTPException(400, "Tuning settings must be an object.")
        if not target_column:
            raise HTTPException(400, "Choose a metadata target before tuning.")
        task = tuning.get("task", "classification")
        if task not in {"classification", "regression"}:
            raise HTTPException(400, "Tuning task must be classification or regression.")
        n_samples = tuning.get("n_samples", 10)
        n_initial_points = tuning.get("n_initial_points", 5)
        coverage_weight = tuning.get("coverage_weight", 0.4)
        if isinstance(n_samples, bool) or not isinstance(n_samples, int) or not 1 <= n_samples <= 100:
            raise HTTPException(400, "Tuning trials must be an integer from 1 to 100.")
        if isinstance(n_initial_points, bool) or not isinstance(n_initial_points, int) or not 1 <= n_initial_points <= n_samples:
            raise HTTPException(400, "Initial samples must be between 1 and the number of trials.")
        if isinstance(coverage_weight, bool) or not isinstance(coverage_weight, (int, float)) or not np.isfinite(coverage_weight) or not 0 <= coverage_weight <= 1:
            raise HTTPException(400, "Coverage weight must be between 0 and 1.")
        if task == "regression":
            try:
                numeric_targets = np.asarray(target_values, dtype=float)
            except (TypeError, ValueError) as exc:
                raise HTTPException(400, "Regression tuning requires a numeric metadata target.") from exc
            if len(numeric_targets) < 5 or not np.isfinite(numeric_targets).all() or np.ptp(numeric_targets) == 0:
                raise HTTPException(400, "Regression tuning requires at least five finite, non-constant target values.")
            if label_strength > 0:
                raise HTTPException(400, "Regression tuning cannot be combined with classification label_strength.")
            if tuning.get("scoring") not in {None, "r2", "r2_score"}:
                raise HTTPException(400, "Regression tuning supports R² scoring only.")
        else:
            counts = Counter(str(value) for value in target_values)
            if len(counts) < 2 or min(counts.values()) < 5:
                raise HTTPException(400, "Classification tuning requires at least two labels and five items per label.")
            if target_strength > 0:
                raise HTTPException(400, "Classification tuning cannot use regression target_strength.")
        settings["tuning"] = {
            "task": task,
            "scoring": tuning.get("scoring") or ("r2" if task == "regression" else "accuracy"),
            "n_samples": n_samples,
            "n_initial_points": n_initial_points,
            "coverage_weight": float(coverage_weight),
        }
    else:
        settings["tuning"] = None
    preprocess_id = settings.get("preprocess_id")
    if not preprocess_id:
        raise HTTPException(400, "Complete preprocessing before starting the IMSTE embedding.")
    preprocess = store.preprocess(str(preprocess_id))
    if (not preprocess or preprocess["dataset_id"] != dataset_id or preprocess["status"] != "succeeded"
            or not preprocess.get("feature_path") or not Path(preprocess["feature_path"]).is_file()):
        raise HTTPException(400, "The selected preprocessing cache is not ready for this dataset.")
    if preprocess["settings"] != vectorizer_options:
        raise HTTPException(400, "Preprocessing settings changed. Reprocess the dataset before fitting IMSTE.")
    run_name = f"{dataset['name']} · {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}"
    run_settings = {
        "vectorizer": vectorizer_options,
        "estimator": estimator_options,
        "target_column": target_column,
        "preprocess_id": preprocess_id,
        "embedding_transitions": transitions,
    }
    run = store.create_run(dataset_id, run_settings, run_name)
    _run_control(run["id"])
    background_tasks.add_task(_run_fit, run["id"])
    return run


def _run_rows(run, values):
    local = run["settings"].get("viewport_refit")
    return [values[index] for index in local["rows"]] if local else values


def _viewport_refit_rows(source, body, xy, *, allow_empty=False):
    bounds = body.get("bounds")
    names = ("xmin", "xmax", "ymin", "ymax")
    if not isinstance(bounds, dict) or any(
        type(bounds.get(name)) not in (float, int) or not -float("inf") < bounds[name] < float("inf") for name in names
    ):
        raise HTTPException(400, "Choose a finite map viewport.")
    x0, x1, y0, y1 = (bounds[name] for name in names)
    if x0 >= x1 or y0 >= y1:
        raise HTTPException(400, "Choose a map viewport with a positive width and height.")
    rows = np.flatnonzero((xy[:, 0] >= x0) & (xy[:, 0] <= x1) & (xy[:, 1] >= y0) & (xy[:, 1] <= y1))
    color_column, hidden = body.get("color_column"), body.get("hidden_categories", [])
    max_hidden = max(100, source.get("settings", {}).get("bridge_cluster_count", 0)) if color_column == CLUSTER_COLUMN else 100
    if not isinstance(hidden, list) or len(hidden) > max_hidden or any(not isinstance(label, str) for label in hidden):
        raise HTTPException(400, "Invalid legend filter.")
    if hidden:
        excluded = set(hidden)
        if color_column == CLUSTER_COLUMN:
            clusters = load_run_clusters(source, len(xy))
            if clusters is None:
                raise HTTPException(400, "This map does not have cluster assignments.")
            rows = [index for index in rows if f"Cluster {int(clusters[index]) + 1}" not in excluded]
        else:
            dataset = store.dataset(source["dataset_id"])
            if not isinstance(color_column, str) or color_column not in dataset["metadata_columns"]:
                raise HTTPException(400, "Invalid legend column.")
            items = _run_rows(source, store.summaries(source["dataset_id"]))
            rows = [index for index in rows if str(items[index]["metadata"].get(color_column, "")) not in excluded]
    if not len(rows) and not allow_empty:
        raise HTTPException(400, "This viewport has no visible points. Pan or zoom out to include at least one.")
    return {name: bounds[name] for name in names}, [int(index) for index in rows]


@app.post("/api/runs/{run_id}/viewport-refit", status_code=202)
def refit_viewport(run_id: str, body: dict[str, Any], background_tasks: BackgroundTasks):
    source = store.run(run_id)
    if not source or source["status"] != "succeeded":
        raise HTTPException(409, "Open a completed map before refitting a viewport.")
    if not source.get("feature_path") or not Path(source["feature_path"]).is_file():
        raise HTTPException(409, "This map has no saved input features to refit.")
    bounds, source_rows = _viewport_refit_rows(source, body, _xy(_coordinates(source)))
    align_to_source = body.get("align_to_source", False)
    if type(align_to_source) is not bool:
        raise HTTPException(400, "Invalid viewport alignment setting.")
    base = source["settings"]
    parent = base.get("viewport_refit")
    # Coordinates and features share parent's local indices; map back to original IDs.
    rows = [parent["rows"][index] for index in source_rows] if parent else source_rows
    depth = parent.get("depth", 1) + 1 if parent else 1
    root_run_id = (parent.get("root_run_id") or parent["source_run_id"]) if parent else run_id
    root_bounds = (parent.get("root_bounds") or parent["bounds"]) if parent else bounds

    estimator = _without_retired_passes(base.get("estimator") or {})
    estimator.update(n_components=2, init_coordinates=None)
    estimator["n_msts"] = min(estimator.get("n_msts", _EXPLORER_FIT_DEFAULTS["n_msts"]), max(1, len(rows) // 2))
    if len(rows) <= max(estimator.get("mst_neighbors", 15), 2 * estimator["n_msts"]) + 1:
        estimator["include_knn_attraction"] = False
    # A completed deterministic viewport fit is reusable when the selected rows,
    # parent, inherited parameters and alignment policy have not changed.
    for candidate in store.runs(source["dataset_id"]):
        settings = candidate["settings"]
        lineage = settings.get("viewport_refit") or {}
        if (candidate["status"] == "succeeded" and lineage.get("source_run_id") == run_id
                and lineage.get("rows") == rows and lineage.get("align_to_source", False) == align_to_source
                and settings.get("estimator") == estimator
                and candidate.get("coordinate_path") and Path(candidate["coordinate_path"]).is_file()):
            return candidate
    local = store.create_run(source["dataset_id"], {
        "estimator": estimator,
        "vectorizer": base.get("vectorizer", {}),
        "target_column": base.get("target_column"),
        "embedding_transitions": base.get("embedding_transitions", DEFAULT_TRANSITIONS),
        "viewport_refit": {"source_run_id": run_id, "source_rows": source_rows, "rows": rows,
                           "bounds": bounds, "count": len(rows), "depth": depth,
                           "root_run_id": root_run_id, "root_bounds": root_bounds, "align_to_source": align_to_source},
    }, f"Viewport refit · level {depth} · {len(rows):,} points")
    _run_control(local["id"])
    background_tasks.add_task(_run_fit, local["id"])
    return local


@app.get("/api/datasets/{dataset_id}/runs")
def list_runs(dataset_id: str) -> list[dict[str, Any]]:
    if not store.dataset(dataset_id):
        raise HTTPException(404, "Dataset not found.")
    return store.runs(dataset_id)


@app.delete("/api/runs/{run_id}")
def delete_run(run_id: str) -> dict[str, bool]:
    try:
        deleted = store.delete_run(run_id)
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc
    if not deleted:
        raise HTTPException(404, "Embedding not found.")
    shutil.rmtree(store.runs_dir / run_id, ignore_errors=True)
    with _tree_lock:
        _trees.pop(run_id, None)
    return {"deleted": True}


@app.delete("/api/datasets/{dataset_id}")
def delete_dataset(dataset_id: str) -> dict[str, bool]:
    try:
        deleted = store.delete_dataset(dataset_id)
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc
    if not deleted:
        raise HTTPException(404, "Dataset not found.")
    for run_id in deleted["run_ids"]:
        shutil.rmtree(store.runs_dir / run_id, ignore_errors=True)
        with _tree_lock:
            _trees.pop(run_id, None)
    for preprocess_id in deleted["preprocess_ids"]:
        shutil.rmtree(store.runs_dir / "preprocessed" / preprocess_id, ignore_errors=True)
    shutil.rmtree(store.datasets_dir / dataset_id, ignore_errors=True)
    _cached_graph_preview.cache_clear()
    _cached_graph_detail.cache_clear()
    _cached_graphviz_svg.cache_clear()
    return {"deleted": True}


@app.get("/api/runs/{run_id}")
def get_run(run_id: str) -> dict[str, Any]:
    run = store.run(run_id)
    if not run:
        raise HTTPException(404, "Run not found.")
    return run


@lru_cache(maxsize=64)
def _saved_run_quality(run_id, column):
    run = store.run(run_id)
    coordinates = _xy(_coordinates(run))
    source = Path(run["feature_path"]) if run.get("feature_path") else None
    try:
        features = _load_matrix(source) if source and source.is_file() else None
    except (OSError, ValueError):
        features = None
    labels = None
    if column:
        items = _run_rows(run, store.summaries(run["dataset_id"]))
        if len(items) == len(coordinates):
            labels = [item.get("metadata", {}).get(column) for item in items]
    options = run["settings"].get("estimator") or {}
    return evaluate_run_quality(features, coordinates, labels, label_column=column,
                                metric=options.get("metric", "euclidean"))


@app.get("/api/runs/{run_id}/quality")
def run_quality(run_id: str, column: str | None = None) -> dict[str, Any]:
    run = get_run(run_id)
    if run["status"] != "succeeded":
        raise HTTPException(409, "Quality measures are available after the fit finishes.")
    columns = store.dataset(run["dataset_id"])["metadata_columns"]
    if column and column not in columns:
        raise HTTPException(400, "Choose a class column from the dataset metadata.")
    if not column:
        options = run["settings"]
        target = options.get("target_column")
        is_regression = (float((options.get("estimator") or {}).get("target_strength") or 0) > 0
                         or (options.get("tuning_results") or {}).get("task") == "regression")
        column = (target if target in columns and not is_regression else class_columns_default(columns))
        if column == target and is_regression:
            column = None
    return _saved_run_quality(run_id, column)


@app.post("/api/runs/{run_id}/pause")
def pause_run(run_id: str) -> dict[str, Any]:
    run = store.run(run_id)
    if not run:
        raise HTTPException(404, "Run not found.")
    if run["status"] == "paused":
        return run
    if run["status"] not in {"queued", "running"}:
        raise HTTPException(409, f"Cannot pause a run with status {run['status']}.")
    control = _run_control(run_id)
    control.resume_event.clear()
    store.update_run(run_id, status="paused")
    return store.run(run_id)


@app.post("/api/runs/{run_id}/resume")
def resume_run(run_id: str, background_tasks: BackgroundTasks) -> dict[str, Any]:
    run = store.run(run_id)
    if not run:
        raise HTTPException(404, "Run not found.")
    if run["status"] != "paused":
        raise HTTPException(409, f"Cannot resume a run with status {run['status']}.")
    with _run_controls_lock:
        control = _run_controls.get(run_id)
        restart_worker = control is None
        if control is None:
            control = RunControl()
            _run_controls[run_id] = control
    if restart_worker:
        store.update_run(run_id, status="running", error=None)
        background_tasks.add_task(_run_fit, run_id, True)
    else:
        control.resume_event.set()
        store.update_run(run_id, status="running", error=None)
    return store.run(run_id)


@app.post("/api/runs/{run_id}/stop")
def stop_run(run_id: str) -> dict[str, Any]:
    run = store.run(run_id)
    if not run:
        raise HTTPException(404, "Run not found.")
    if run["status"] not in {"queued", "running", "paused", "stopping"}:
        raise HTTPException(409, f"Cannot stop a run with status {run['status']}.")
    with _run_controls_lock:
        control = _run_controls.get(run_id)
    if control is None:
        store.update_run(run_id, status="cancelled", stage="cancelled", error=None)
    else:
        control.cancel_event.set()
        control.resume_event.set()
        store.update_run(run_id, status="stopping", stage=run["stage"])
    return store.run(run_id)


def _map_size_fields(item: dict[str, Any], visual_sizes: list[int | None], index: int) -> dict[str, int]:
    if "word_count" in item:
        return {"word_count": item["word_count"]}
    if index < len(visual_sizes) and (size := visual_sizes[index]) is not None:
        return {"item_size": size}
    return {}


@app.get("/api/runs/{run_id}/view")
def view_points(
    run_id: str,
    xmin: float | None = None,
    xmax: float | None = None,
    ymin: float | None = None,
    ymax: float | None = None,
    limit: int = Query(10_000, ge=1, le=1_000_000),
) -> dict[str, Any]:
    run = store.run(run_id)
    if not run or run["status"] != "succeeded":
        raise HTTPException(409, "Run is not ready.")
    return _view_points(run, _coordinates(run), xmin=xmin, xmax=xmax, ymin=ymin, ymax=ymax, limit=limit)


@app.get("/api/runs/{run_id}/preview")
def preview_points(run_id: str, after_epoch: int = 0, generation: str | None = None, replay: bool = False, after_frame: int | None = None) -> dict[str, Any] | None:
    """Next available frame; saved-map endpoints remain completed-map only."""
    run = get_run(run_id)
    if run["status"] not in {"queued", "running", "paused", "stopping"} and not (replay and run["status"] == "succeeded"):
        return None
    frame = _live_embeddings.next(run_id, after_epoch, generation, after_sequence=after_frame)
    if frame is None:
        return None
    return {**_view_points(run, frame.coordinates, limit=1_000_000, preview=True),
            "generation": frame.generation, "epoch": frame.epoch, "total_epochs": frame.total,
            "sequence": frame.sequence, "stage": frame.stage, "step": frame.step, "stage_steps": frame.stage_steps}


def _view_points(run, coords, *, xmin=None, xmax=None, ymin=None, ymax=None, limit=10_000, preview=False):
    dataset = store.dataset(run["dataset_id"])
    items = _run_rows(run, store.summaries(dataset["id"]))
    xy = _xy(coords)
    minimum = xy.min(axis=0)
    maximum = xy.max(axis=0)
    padding = np.maximum((maximum - minimum) * 0.04, 0.05)
    bounds = {
        "xmin": float(minimum[0] - padding[0]), "xmax": float(maximum[0] + padding[0]),
        "ymin": float(minimum[1] - padding[1]), "ymax": float(maximum[1] + padding[1]),
    }
    mask = np.ones(len(xy), dtype=bool)
    if xmin is not None and xmax is not None and ymin is not None and ymax is not None:
        mask = (xy[:, 0] >= xmin) & (xy[:, 0] <= xmax) & (xy[:, 1] >= ymin) & (xy[:, 1] <= ymax)
    indexes = np.flatnonzero(mask)
    result: dict[str, Any] = {"visible_count": int(len(indexes)), "bounds": bounds}
    if len(indexes) <= limit:
        clusters = None if preview else load_run_clusters(run, len(xy))
        sizes = store.visual_sizes(dataset["id"], dataset["modality"])
        if sizes:
            sizes = _run_rows(run, sizes)
        result["points"] = [
            {"id": items[index]["id"], "row": int(index), "x": float(xy[index, 0]), "y": float(xy[index, 1]),
             "metadata": items[index].get("metadata", {}),
             **_map_size_fields(items[index], sizes, index), **cluster_field(clusters, index)}
            for index in indexes
        ]
    return result


@app.get("/api/runs/{run_id}/pick")
def pick_point(run_id: str, x: float, y: float, max_distance: float | None = None) -> dict[str, Any]:
    run = store.run(run_id)
    if not run or run["status"] != "succeeded":
        raise HTTPException(409, "Run is not ready.")
    coords = _coordinates(run)
    distance, index = _tree(run_id, coords).query([x, y])
    if max_distance is not None and distance > max_distance:
        raise HTTPException(404, "No point is close to the selected location.")
    dataset = store.dataset(run["dataset_id"])
    return {
        "id": _run_rows(run, store.item_ids(dataset["id"]))[int(index)],
        "distance": float(distance),
        "x": float(coords[int(index), 0]),
        "y": float(coords[int(index), 1]),
    }


@app.post("/api/runs/{run_id}/outliers")
def viewport_outliers(run_id: str, body: dict[str, Any]) -> dict[str, Any]:
    """Rank candidates by notebook LOF on the visible 2D embedding, without refitting."""
    run = store.run(run_id)
    if not run or run["status"] != "succeeded":
        raise HTTPException(409, "Run is not ready.")
    k, count = body.get("k", 15), body.get("count", 24)
    if type(k) is not int or not 1 <= k <= 100 or type(count) is not int or not 1 <= count <= 100:
        raise HTTPException(400, "Choose 1–100 neighbors and 1–100 candidates.")
    xy = _xy(_coordinates(run))
    _, rows = _viewport_refit_rows(run, body, xy, allow_empty=True)
    effective_k = min(k, max(0, len(rows) - 1))
    result = {"visible_count": len(rows), "k": effective_k, "outliers": []}
    if len(rows) < 3:
        return result
    scores, mutual, ranked, _ = _score_embedding(xy[rows], effective_k)
    dataset = store.dataset(run["dataset_id"])
    items = _run_rows(run, store.summaries(dataset["id"]))
    sizes = store.visual_sizes(dataset["id"], dataset["modality"])
    if sizes:
        sizes = _run_rows(run, sizes)
    clusters = load_run_clusters(run, len(xy))
    for rank, local_index in enumerate(ranked[:count], 1):
        index = rows[int(local_index)]
        result["outliers"].append({
            "id": items[index]["id"], "row": index,
            "x": float(xy[index, 0]), "y": float(xy[index, 1]),
            "metadata": items[index].get("metadata", {}),
            "lof": float(scores[local_index]), "mutual_neighbors": int(mutual[local_index]),
            "rank": rank, **_map_size_fields(items[index], sizes, index),
            **cluster_field(clusters, index),
        })
    return result


def _neighbor_legend_rows(run, dataset, items, clusters, legend_filter):
    """Return sorted original row indices eligible for local inspection."""
    if not legend_filter:
        return None
    try:
        spec = json.loads(legend_filter)
        column = spec["column"]
        mode = spec["mode"]
        labels = spec["categories"]
        if mode not in ("include", "exclude") or not isinstance(labels, list) or any(not isinstance(v, str) for v in labels):
            raise ValueError
    except (ValueError, KeyError, TypeError):
        raise HTTPException(400, "Invalid legend filter.")
    if column == CLUSTER_COLUMN:
        if clusters is None:
            raise HTTPException(400, "This map does not have cluster assignments.")
        categories = [f"Cluster {int(c) + 1}" for c in clusters]
    elif isinstance(column, str) and column in dataset["metadata_columns"]:
        def category(item):
            value = item.get("metadata", {}).get(column)
            if value is None:
                return ""
            if isinstance(value, bool):
                return str(value).lower()
            if isinstance(value, float) and value.is_integer():
                return str(int(value))
            return str(value)
        categories = [category(item) for item in items]
    else:
        raise HTTPException(400, "Invalid legend column.")
    selected = set(labels)
    return np.asarray([i for i, label in enumerate(categories)
                       if (label in selected) == (mode == "include")], dtype=np.intp)


@app.get("/api/runs/{run_id}/neighbors")
def neighbors(run_id: str, item_id: str, count: int = Query(100, ge=1, le=500), legend_filter: str | None = None) -> dict[str, Any]:
    run = store.run(run_id)
    if not run or run["status"] != "succeeded":
        raise HTTPException(409, "Run is not ready.")
    dataset = store.dataset(run["dataset_id"])
    items = _run_rows(run, store.summaries(dataset["id"]))
    index_by_id = {item["id"]: index for index, item in enumerate(items)}
    if item_id not in index_by_id:
        raise HTTPException(404, "Item not found.")
    coords = _coordinates(run)
    xy = _xy(coords)
    clusters = load_run_clusters(run, len(xy))
    index = index_by_id[item_id]
    eligible = _neighbor_legend_rows(run, dataset, items, clusters, legend_filter)
    if eligible is None:
        distances, indexes = _tree(run_id, coords).query(xy[index], k=min(count + 1, len(items)))
    elif index not in eligible:
        distances, indexes = [], []
    else:
        eligible = eligible[eligible != index]
        all_distances = np.linalg.norm(xy[eligible] - xy[index], axis=1)
        ranked = np.argsort(all_distances, kind="stable")[:count]
        distances, indexes = all_distances[ranked], eligible[ranked]
    sizes = store.visual_sizes(dataset["id"], dataset["modality"])
    if sizes:
        sizes = _run_rows(run, sizes)
    result = []
    for distance, neighbor_index in zip(np.atleast_1d(distances), np.atleast_1d(indexes)):
        if int(neighbor_index) == index:
            continue
        result.append({
            "id": items[int(neighbor_index)]["id"],
            "x": float(xy[int(neighbor_index), 0]), "y": float(xy[int(neighbor_index), 1]),
            "distance": float(distance), "metadata": items[int(neighbor_index)].get("metadata", {}),
            **_map_size_fields(items[int(neighbor_index)], sizes, int(neighbor_index)),
            **cluster_field(clusters, int(neighbor_index)),
        })
    center = {"id": item_id, "x": float(xy[index, 0]), "y": float(xy[index, 1]),
              "metadata": items[index].get("metadata", {})}
    center.update(_map_size_fields(items[index], sizes, index))
    center.update(cluster_field(clusters, index))
    return {"center": center, "neighbors": result, "legend_filtered": eligible is not None}


@app.get("/api/runs/{run_id}/agreement")
def run_neighborhood_agreement(run_id: str, item_id: str, k: int = Query(15, ge=1, le=100)) -> dict[str, Any]:
    """Inspect exact input-space and map-space neighbors of one anchor."""
    run = store.run(run_id)
    if not run or run["status"] != "succeeded":
        raise HTTPException(409, "Run is not ready.")
    path = Path(run["feature_path"]) if run.get("feature_path") else None
    if path is None or not path.is_file():
        raise HTTPException(409, "Original input features are unavailable for this map.")
    dataset = store.dataset(run["dataset_id"])
    items = _run_rows(run, store.summaries(dataset["id"]))
    index_by_id = {item["id"]: index for index, item in enumerate(items)}
    if item_id not in index_by_id:
        raise HTTPException(404, "Item not found.")
    xy = _xy(_coordinates(run))
    metric = (run["settings"].get("estimator") or {}).get("metric", "euclidean")
    try:
        result = neighborhood_agreement(_load_matrix(path), xy, index_by_id[item_id], k, metric)
    except (ValueError, OSError) as exc:
        raise HTTPException(409, str(exc)) from exc
    clusters = load_run_clusters(run, len(xy))
    sizes = store.visual_sizes(dataset["id"], dataset["modality"])
    if sizes:
        sizes = _run_rows(run, sizes)
    for point in result["neighbors"]:
        index = point["row"]
        point.update(id=items[index]["id"], x=float(xy[index, 0]), y=float(xy[index, 1]),
                     metadata=items[index].get("metadata", {}),
                     **_map_size_fields(items[index], sizes, index), **cluster_field(clusters, index))
    result.update(metric=metric, item_id=item_id, total=len(xy))
    return result


def _compute_agreement_colors(run, feature_path, cache_path, key):
    temp_path = None
    def progress(fraction):
        with _agreement_color_lock:
            _agreement_color_jobs[key]["progress"] = fraction
    try:
        xy = _xy(_coordinates(run))
        metric = (run["settings"].get("estimator") or {}).get("metric", "euclidean")
        values = agreement_fractions(_load_matrix(feature_path), xy, AGREEMENT_COLOR_K, metric, progress)
        # Write atomically into the completed run directory, never recreate a
        # run directory which was deleted while this diagnostic was computing.
        with tempfile.NamedTemporaryFile(dir=cache_path.parent, suffix=".npy", delete=False) as handle:
            temp_path = Path(handle.name)
            np.save(handle, values)
        os.replace(temp_path, cache_path)
        with _agreement_color_lock:
            _agreement_color_jobs.pop(key, None)
    except Exception as exc:
        with _agreement_color_lock:
            _agreement_color_jobs[key] = {"status": "error", "message": str(exc)}
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


@app.get("/api/runs/{run_id}/agreement-colors")
def run_agreement_colors(run_id: str, retry: bool = False):
    """Start or poll an exact cached 15-neighbor agreement diagnostic."""
    run = store.run(run_id)
    if not run or run["status"] != "succeeded":
        raise HTTPException(409, "Run is not ready.")
    feature_path = Path(run["feature_path"]) if run.get("feature_path") else None
    coordinate_path = Path(run["coordinate_path"])
    if feature_path is None or not feature_path.is_file() or not coordinate_path.is_file():
        raise HTTPException(409, "Original input features are unavailable for this map.")
    xy = _xy(_coordinates(run))
    cache_path = coordinate_path.parent / f"agreement-k{AGREEMENT_COLOR_K}-v1.npy"
    metric = (run["settings"].get("estimator") or {}).get("metric", "euclidean")
    version = max(feature_path.stat().st_mtime_ns, coordinate_path.stat().st_mtime_ns)
    key = f"{cache_path}:{version}:{metric}"
    k = min(AGREEMENT_COLOR_K, max(0, len(xy)-1))
    with _agreement_color_lock:
        if cache_path.is_file() and cache_path.stat().st_mtime_ns >= version:
            try:
                values = np.load(cache_path, allow_pickle=False)
                if values.shape == (len(xy),) and np.isfinite(values).all():
                    return {"status": "ready", "k": k, "values": values.tolist(), "metric": metric}
            except (OSError, ValueError):
                pass
        job = _agreement_color_jobs.get(key)
        if job is None or (retry and job["status"] == "error"):
            job = _agreement_color_jobs[key] = {"status": "running", "progress": 0.0, "started_at": datetime.now(timezone.utc).isoformat()}
            _agreement_color_executor.submit(_compute_agreement_colors, run, feature_path, cache_path, key)
        return {**job, "k": k, "metric": metric}


@app.post("/api/datasets/{dataset_id}/previews")
def source_previews(dataset_id: str, payload: dict[str, Any]) -> list[dict[str, Any]]:
    dataset = store.dataset(dataset_id)
    if not dataset:
        raise HTTPException(404, "Dataset not found.")
    item_ids = payload.get("item_ids")
    if not isinstance(item_ids, list) or not item_ids or len(item_ids) > 121:
        raise HTTPException(400, "Request between 1 and 121 item IDs.")
    output = []
    for item_id in dict.fromkeys(str(value) for value in item_ids):
        item = store.item(dataset_id, item_id)
        if not item:
            continue
        preview: dict[str, Any] = {
            "id": item["id"],
            "modality": dataset["modality"],
            "metadata": item.get("metadata", {}),
        }
        if dataset["modality"] == "text":
            preview["text"] = item.get("text", "")
        elif dataset["modality"] == "image":
            preview["asset_url"] = f"/api/datasets/{quote(dataset_id)}/asset?item_id={quote(item_id, safe='')}"
        elif dataset["modality"] == "tabular":
            preview["vector"] = item["vector"][:24]
        else:
            graph_view, node_count, edge_count = _cached_graph_preview(dataset_id, item_id)
            preview["graph_view"] = graph_view
            preview["metadata"] = {
                **item.get("metadata", {}),
                "node_count": node_count,
                "edge_count": edge_count,
            }
        output.append(preview)
    return output


def _circular_graph_view(graph: nx.Graph) -> dict[str, Any]:
    """Build a compact, deterministic graph layout for neighborhood cells."""
    nodes = list(graph.nodes(data=True))
    if not nodes:
        return {"nodes": [], "edges": []}
    positions = nx.circular_layout(graph)
    return {
        "nodes": [
            {"id": str(node), "x": float((positions[node][0] + 1) / 2),
             "y": float((positions[node][1] + 1) / 2),
             **({"label": str(attrs["label"])} if attrs.get("label") is not None else {})}
            for node, attrs in nodes
        ],
        "edges": [{"source": str(source), "target": str(target)} for source, target in graph.edges()],
    }


@app.get("/api/datasets/{dataset_id}/item")
def get_item(dataset_id: str, item_id: str, graph_layout: str = "kamada_kawai") -> dict[str, Any]:
    dataset = store.dataset(dataset_id)
    if not dataset:
        raise HTTPException(404, "Dataset not found.")
    item = store.item(dataset_id, item_id)
    if not item:
        raise HTTPException(404, "Item not found.")
    result = {key: value for key, value in item.items() if key not in {"asset_path", "graph"}}
    if item.get("asset_path"):
        result["asset_url"] = f"/api/datasets/{quote(dataset_id)}/asset?item_id={quote(item_id, safe='')}"
    if dataset["modality"] == "graph":
        if graph_layout == "force":
            graph = item["graph"]
            nodes = [node if isinstance(node, dict) else {"id": node} for node in graph["nodes"]]
            result["force_graph"] = {
                "directed": bool(graph.get("directed")),
                "nodes": [
                    {"id": str(node["id"]), "label": str(node.get("label") or node["id"]),
                     "node_type": str(node.get("node_type") or ""), "focal": node.get("focal") is True}
                    for node in nodes
                ],
                "edges": [
                    {"source": str(edge["source"]), "target": str(edge["target"]),
                     "label": str(edge.get("label") or edge.get("relation") or "")}
                    for edge in graph["edges"]
                ],
            }
            result["metadata"] = {**item.get("metadata", {}), "node_count": len(nodes), "edge_count": len(graph["edges"])}
            return {"id": item["id"], "modality": dataset["modality"], **result}
        if graph_layout in {"preview", "dot"}:
            graph_view, node_count, edge_count = _cached_graph_preview(dataset_id, item_id)
            result["graph_svg_url"] = f"/api/datasets/{quote(dataset_id, safe='')}/graphviz.svg?item_id={quote(item_id, safe='')}&style=studio-v1"
        else:
            graph_view, node_count, edge_count = _cached_graph_detail(dataset_id, item_id, graph_layout)
        result["graph_view"] = graph_view
        result["metadata"] = {**item.get("metadata", {}), "node_count": node_count, "edge_count": edge_count}
    return {"id": item["id"], "modality": dataset["modality"], **result}


@app.get("/api/datasets/{dataset_id}/graphviz.svg")
def graphviz_svg(dataset_id: str, item_id: str) -> Response:
    dataset = store.dataset(dataset_id)
    if not dataset:
        raise HTTPException(404, "Dataset not found.")
    if dataset["modality"] != "graph":
        raise HTTPException(400, "Dataset does not contain graph items.")
    return Response(
        _cached_graphviz_svg(dataset_id, item_id), media_type="image/svg+xml",
        headers={
            "Cache-Control": "private, max-age=3600",
            "Content-Security-Policy": "default-src 'none'; sandbox",
            "X-Content-Type-Options": "nosniff",
        },
    )


@app.get("/api/datasets/{dataset_id}/asset")
def get_asset(dataset_id: str, item_id: str) -> FileResponse:
    item = store.item(dataset_id, item_id)
    if not item or not item.get("asset_path"):
        raise HTTPException(404, "Image not found.")
    path = (store.datasets_dir / dataset_id / "assets" / item["asset_path"]).resolve()
    if store.datasets_dir.resolve() not in path.parents or not path.is_file():
        raise HTTPException(404, "Image not found.")
    return FileResponse(path, headers={"Cache-Control": "private, max-age=3600"})


@app.get("/")
def frontend() -> FileResponse:
    path = Path(__file__).resolve().parents[2] / "frontend" / "dist" / "index.html"
    if not path.is_file():
        raise HTTPException(503, "Frontend is not built. Run npm run build in webapp/frontend.")
    return FileResponse(path)
