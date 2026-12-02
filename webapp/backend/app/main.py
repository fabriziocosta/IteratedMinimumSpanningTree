"""FastAPI entry point for the standalone IMSTE explorer."""

from __future__ import annotations

import inspect
import io
import json
import shutil
import threading
from functools import lru_cache
from pathlib import Path
from typing import Any
from urllib.parse import quote

import networkx as nx
import numpy as np
from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from scipy.sparse import issparse, save_npz
from scipy.spatial import cKDTree

from imste import IteratedMinimumSpanningTreeEmbedder
from imste._preprocessing import fit_transform_input, make_preprocessor

from .ingest import parse_upload
from .store import Store


app = FastAPI(title="IMSTE Explorer", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
store = Store()
_frontend_dist = Path(__file__).resolve().parents[2] / "frontend" / "dist"
if (_frontend_dist / "assets").is_dir():
    app.mount("/assets", StaticFiles(directory=_frontend_dist / "assets"), name="frontend-assets")
_trees: dict[str, cKDTree] = {}
_tree_lock = threading.Lock()
_estimator_signature = inspect.signature(IteratedMinimumSpanningTreeEmbedder)
_excluded_params = {"progress_callback", "mst_progress_callback", "input_preprocessor"}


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
        graph = nx.Graph()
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
    if graph_layout == "dot":
        if shutil.which("dot") is None:
            raise HTTPException(503, "Graphviz dot is not available on this server.")
        try:
            positions = nx.nx_pydot.graphviz_layout(graph, prog="dot")
        except Exception as exc:
            raise HTTPException(503, f"Graphviz layout failed: {exc}") from exc
    elif graph_layout == "kamada_kawai":
        positions = nx.kamada_kawai_layout(graph)
    else:
        raise HTTPException(400, "Graph layout must be kamada_kawai or dot.")
    nodes = list(graph.nodes(data=True))
    coords = np.array([positions[node] for node, _ in nodes], dtype=float)
    span = np.maximum(coords.max(axis=0) - coords.min(axis=0), 1e-9)
    coords = (coords - coords.min(axis=0)) / span
    graph_view = {
        "nodes": [{"id": str(node), "x": float(coords[i, 0]), "y": float(coords[i, 1]), "metadata": attrs}
                  for i, (node, attrs) in enumerate(nodes)],
        "edges": [{"source": str(source), "target": str(target)} for source, target in graph.edges()],
    }
    return graph_view, graph.number_of_nodes(), graph.number_of_edges()


def _raw_inputs(dataset: dict[str, Any], items: list[dict[str, Any]]) -> list[Any]:
    if dataset["modality"] == "text":
        return [item["text"] for item in items]
    if dataset["modality"] == "image":
        return [str(store.datasets_dir / dataset["id"] / "assets" / item["asset_path"]) for item in items]
    return _graph_objects(items)


def _save_matrix(path: Path, matrix: Any) -> None:
    if issparse(matrix):
        save_npz(path.with_suffix(".npz"), matrix.tocsr())
    else:
        np.save(path.with_suffix(".npy"), np.asarray(matrix, dtype=np.float32))


def _run_fit(run_id: str) -> None:
    run = store.run(run_id)
    if not run:
        return
    dataset = store.dataset(run["dataset_id"])
    if not dataset:
        store.update_run(run_id, status="failed", stage="failed", error="Dataset was not found.")
        return
    work_dir = store.run_dir(run_id)
    items = store.items(dataset["id"])
    settings = run["settings"]
    try:
        store.update_run(run_id, status="running", stage="vectorizing", progress=0.01, error=None)
        preprocessor = make_preprocessor(dataset["modality"], options=settings.get("vectorizer", {}))
        features = fit_transform_input(preprocessor, _raw_inputs(dataset, items))
        feature_path = work_dir / ("features.npz" if issparse(features) else "features.npy")
        _save_matrix(work_dir / "features", features)

        estimator_options = dict(settings.get("estimator", {}))
        estimator_options["progress_callback"] = lambda done, total: store.update_run(
            run_id, status="running", stage="optimizing", progress=0.1 + 0.9 * done / max(total, 1)
        )
        estimator_options["mst_progress_callback"] = lambda done, total, detail: store.update_run(
            run_id, status="running", stage=f"building graph: {detail}", progress=min(0.1, 0.01 + 0.09 * done / max(total, 1))
        )
        estimator = IteratedMinimumSpanningTreeEmbedder(**estimator_options)
        target_column = settings.get("target_column")
        y = None
        if target_column:
            y = np.asarray([item.get("metadata", {}).get(target_column) for item in items])
            if float(estimator_options.get("target_strength") or 0) > 0:
                y = y.astype(float)
        coordinates = estimator.fit_transform(features, y=y) if y is not None else estimator.fit_transform(features)
        coordinates_path = work_dir / "coordinates.npy"
        np.save(coordinates_path, np.asarray(coordinates, dtype=np.float32))
        store.update_run(
            run_id,
            status="succeeded",
            stage="complete",
            progress=1.0,
            feature_path=str(feature_path),
            coordinate_path=str(coordinates_path),
        )
        _trees.pop(run_id, None)
    except Exception as exc:  # expose a concise job failure to the UI
        store.update_run(run_id, status="failed", stage="failed", error=f"{type(exc).__name__}: {exc}")


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/graph-layouts")
def graph_layouts() -> dict[str, Any]:
    try:
        import pydot  # noqa: F401
        dot_available = shutil.which("dot") is not None
    except ImportError:
        dot_available = False
    return {"available": ["kamada_kawai", *( ["dot"] if dot_available else [] )]}


@app.get("/api/estimator-parameters")
def estimator_parameters() -> list[dict[str, Any]]:
    output = []
    for name, parameter in _estimator_signature.parameters.items():
        if name in _excluded_params:
            continue
        default = parameter.default
        if default is inspect.Parameter.empty:
            continue
        output.append({
            "name": name,
            "default": _json_value(default),
            "kind": "json" if name == "init_coordinates" else type(default).__name__,
        })
    return output


@app.get("/api/datasets")
def list_datasets() -> list[dict[str, Any]]:
    return store.datasets()


@app.post("/api/datasets")
async def upload_dataset(
    modality: str = Form(...),
    text_column: str = Form("text"),
    id_column: str = Form("id"),
    file: UploadFile = File(...),
) -> dict[str, Any]:
    if modality not in {"text", "image", "graph"}:
        raise HTTPException(400, "Modality must be text, image, or graph.")
    contents = await file.read()
    if not contents:
        raise HTTPException(400, "Uploaded file is empty.")
    items = parse_upload(
        modality,
        file.filename or "dataset",
        contents,
        text_column=text_column,
        id_column=id_column,
    )
    name = Path(file.filename or f"{modality}-dataset").stem
    try:
        return store.create_dataset(name, modality, items)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.get("/api/datasets/{dataset_id}")
def get_dataset(dataset_id: str) -> dict[str, Any]:
    dataset = store.dataset(dataset_id)
    if not dataset:
        raise HTTPException(404, "Dataset not found.")
    return dataset


@app.post("/api/datasets/{dataset_id}/runs")
def create_run(
    dataset_id: str,
    background_tasks: BackgroundTasks,
    settings: dict[str, Any],
) -> dict[str, Any]:
    dataset = store.dataset(dataset_id)
    if not dataset:
        raise HTTPException(404, "Dataset not found.")
    if len(store.items(dataset_id)) < 2:
        raise HTTPException(400, "At least two items are required to fit IMSTE.")
    vectorizer_options = settings.get("vectorizer", {})
    estimator_options = settings.get("estimator", {})
    allowed = {item["name"] for item in estimator_parameters()}
    unknown = set(estimator_options) - allowed
    if unknown:
        raise HTTPException(400, f"Unknown estimator settings: {sorted(unknown)}")
    if dataset["modality"] in {"text", "image"}:
        vectorizer_allowed = {"model_name", "batch_size", "device"}
    else:
        vectorizer_allowed = {"radius", "distance", "nbits", "parallel"}
    unknown_vectorizer = set(vectorizer_options) - vectorizer_allowed
    if unknown_vectorizer:
        raise HTTPException(400, f"Unknown vectorizer settings: {sorted(unknown_vectorizer)}")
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
    run = store.create_run(dataset_id, {
        "vectorizer": vectorizer_options,
        "estimator": estimator_options,
        "target_column": target_column,
    })
    background_tasks.add_task(_run_fit, run["id"])
    return run


@app.get("/api/datasets/{dataset_id}/runs")
def list_runs(dataset_id: str) -> list[dict[str, Any]]:
    if not store.dataset(dataset_id):
        raise HTTPException(404, "Dataset not found.")
    return store.runs(dataset_id)


@app.get("/api/runs/{run_id}")
def get_run(run_id: str) -> dict[str, Any]:
    run = store.run(run_id)
    if not run:
        raise HTTPException(404, "Run not found.")
    return run


@app.get("/api/runs/{run_id}/view")
def view_points(
    run_id: str,
    xmin: float | None = None,
    xmax: float | None = None,
    ymin: float | None = None,
    ymax: float | None = None,
    limit: int = Query(10_000, ge=1, le=10_000),
) -> dict[str, Any]:
    run = store.run(run_id)
    if not run or run["status"] != "succeeded":
        raise HTTPException(409, "Run is not ready.")
    coords = _coordinates(run)
    dataset = store.dataset(run["dataset_id"])
    items = store.summaries(dataset["id"])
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
        result["points"] = [
            {"id": items[index]["id"], "x": float(xy[index, 0]), "y": float(xy[index, 1]),
             "metadata": items[index].get("metadata", {})}
            for index in indexes
        ]
    return result


@app.get("/api/runs/{run_id}/raster.png")
def raster(
    run_id: str,
    xmin: float,
    xmax: float,
    ymin: float,
    ymax: float,
    width: int = Query(1000, ge=100, le=2400),
    height: int = Query(700, ge=100, le=1800),
) -> Response:
    run = store.run(run_id)
    if not run or run["status"] != "succeeded":
        raise HTTPException(409, "Run is not ready.")
    try:
        import datashader as ds
        import datashader.transfer_functions as tf
        import pandas as pd
    except ImportError as exc:
        raise HTTPException(503, "Datashader is not installed.") from exc
    coords = _xy(_coordinates(run))
    frame = pd.DataFrame({"x": coords[:, 0], "y": coords[:, 1]})
    canvas = ds.Canvas(plot_width=width, plot_height=height, x_range=(xmin, xmax), y_range=(ymin, ymax))
    aggregate = canvas.points(frame, "x", "y", agg=ds.count())
    shaded = tf.shade(aggregate, cmap=["#161b2d", "#5ea5ff", "#f6c96b"], how="eq_hist")
    image = shaded.to_pil()
    output = io.BytesIO()
    image.save(output, format="PNG")
    return Response(output.getvalue(), media_type="image/png", headers={"Cache-Control": "no-store"})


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
    return {"id": store.item_ids(dataset["id"])[int(index)], "distance": float(distance)}


@app.get("/api/runs/{run_id}/neighbors")
def neighbors(run_id: str, item_id: str, count: int = Query(100, ge=1, le=500)) -> dict[str, Any]:
    run = store.run(run_id)
    if not run or run["status"] != "succeeded":
        raise HTTPException(409, "Run is not ready.")
    dataset = store.dataset(run["dataset_id"])
    items = store.summaries(dataset["id"])
    index_by_id = {item["id"]: index for index, item in enumerate(items)}
    if item_id not in index_by_id:
        raise HTTPException(404, "Item not found.")
    coords = _coordinates(run)
    xy = _xy(coords)
    index = index_by_id[item_id]
    distances, indexes = _tree(run_id, coords).query(xy[index], k=min(count + 1, len(items)))
    result = []
    for distance, neighbor_index in zip(np.atleast_1d(distances), np.atleast_1d(indexes)):
        if int(neighbor_index) == index:
            continue
        result.append({
            "id": items[int(neighbor_index)]["id"],
            "x": float(xy[int(neighbor_index), 0]), "y": float(xy[int(neighbor_index), 1]),
            "distance": float(distance), "metadata": items[int(neighbor_index)].get("metadata", {}),
        })
    return {"center": {"id": item_id, "x": float(xy[index, 0]), "y": float(xy[index, 1])}, "neighbors": result}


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
            {"id": str(node), "x": float((positions[node][0] + 1) / 2), "y": float((positions[node][1] + 1) / 2)}
            for node, _ in nodes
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
        graph_view, node_count, edge_count = _cached_graph_detail(dataset_id, item_id, graph_layout)
        result["graph_view"] = graph_view
        result["metadata"] = {**item.get("metadata", {}), "node_count": node_count, "edge_count": edge_count}
    return {"id": item["id"], "modality": dataset["modality"], **result}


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
