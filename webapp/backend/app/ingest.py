"""Small, explicit parsers for supported upload formats."""

from __future__ import annotations

import csv
import io
import json
import math
import zipfile
from pathlib import PurePosixPath
from typing import Any

from fastapi import HTTPException


def parse_upload(
    modality: str,
    filename: str,
    payload: bytes,
    *,
    text_column: str = "text",
    id_column: str = "id",
    label_column: str = "",
) -> list[dict[str, Any]]:
    try:
        if modality == "text":
            return _parse_text(filename, payload, text_column, id_column)
        if modality == "image":
            return _parse_images(payload)
        if modality == "tabular":
            return _parse_tabular(filename, payload, id_column, label_column)
        if modality == "graph":
            return _parse_graphs(payload)
    except (ValueError, KeyError, UnicodeDecodeError, json.JSONDecodeError, zipfile.BadZipFile, csv.Error) as exc:
        raise HTTPException(400, f"Could not read dataset: {exc}") from exc
    raise HTTPException(400, "Modality must be text, image, graph, or tabular.")


def _parse_tabular(filename: str, payload: bytes, id_column: str, label_column: str = "") -> list[dict[str, Any]]:
    """Read finite numeric CSV features without treating labels as input."""
    if not filename.lower().endswith(".csv"):
        raise ValueError("Tabular data must be a UTF-8 CSV file.")
    reader = csv.reader(io.StringIO(payload.decode("utf-8-sig"), newline=""), strict=True)
    header = [name.strip() for name in next(reader, [])]
    if not header or any(not name for name in header) or len(set(header)) != len(header):
        raise ValueError("Use a header with unique, non-empty column names.")
    rows = [row for row in reader if row]
    if not rows:
        raise ValueError("The table has no data rows.")
    for index, row in enumerate(rows, 2):
        if len(row) != len(header):
            raise ValueError(f"CSV row {index} has {len(row)} values; expected {len(header)}.")
    id_index = header.index(id_column) if id_column in header else None
    label_index = header.index(label_column) if label_column and label_column in header else None
    declared = [i for i, name in enumerate(header) if i not in {id_index, label_index} and name.startswith("feature:")]
    reserved = {"id", "label", "labels", "class", "category", "target", "split", "name", "cell_type"}
    def safe_float(value):
        number = float(value)
        if not math.isfinite(number) or abs(number) > 3.402823466e38:
            raise ValueError("value is not finite or exceeds the supported number range")
        return number
    def numeric_column(i):
        try:
            return [safe_float(row[i]) for row in rows]
        except ValueError:
            return None
    if declared:
        features = declared
        names = [header[i][len("feature:"):].strip() for i in features]
        if not all(names) or len(set(names)) != len(names):
            raise ValueError("Feature columns must have unique, non-empty names after feature:.")
        try:
            vectors = [[safe_float(row[i]) for i in features] for row in rows]
        except ValueError as exc:
            raise ValueError("All feature: columns must contain a finite number on every row.") from exc
    else:
        features, columns = [], []
        for i, name in enumerate(header):
            if i not in {id_index, label_index} and name.lower() not in reserved and not name.startswith("meta:"):
                values = numeric_column(i)
                if values is not None:
                    features.append(i)
                    columns.append(values)
        names = [header[i] for i in features]
        vectors = [list(row) for row in zip(*columns)]
    if not features:
        raise ValueError("No numeric feature columns found. Use numeric columns or prefix them with feature:.")
    if len(features) > 4096:
        raise ValueError("Tabular uploads support at most 4,096 numeric features.")
    excluded = set(features) | {id_index}
    metadata_columns = [(i, name.removeprefix("meta:")) for i, name in enumerate(header) if i not in excluded]
    metadata_names = [name for _, name in metadata_columns]
    if not all(metadata_names) or len(set(metadata_names)) != len(metadata_names):
        raise ValueError("Metadata columns must retain unique names after meta:.")
    return [
        {"id": (row[id_index].strip() if id_index is not None else "") or str(j + 1),
         "vector": vector, "feature_names": names,
         "metadata": {name: row[i] for i, name in metadata_columns}}
        for j, (row, vector) in enumerate(zip(rows, vectors))
    ]


def _parse_text(filename: str, payload: bytes, text_column: str, id_column: str) -> list[dict[str, Any]]:
    text = payload.decode("utf-8-sig")
    if filename.lower().endswith(".csv"):
        # Text corpora can contain long documents (20 Newsgroups has some
        # over 150k characters), beyond csv's 128 KiB default field limit.
        csv.field_size_limit(max(csv.field_size_limit(), 16 * 1024 * 1024))
        rows = list(csv.DictReader(io.StringIO(text)))
    else:
        value = json.loads(text)
        rows = value.get("items", value) if isinstance(value, dict) else value
    if not isinstance(rows, list) or not rows:
        raise ValueError("Text data must contain a non-empty array of records.")
    if not all(isinstance(row, dict) for row in rows):
        raise ValueError("Each text record must be an object with a text field.")
    text_key = text_column
    if text_key not in rows[0]:
        raise ValueError(f"Text field {text_key!r} is not present. Set the text column during upload.")
    result = []
    for index, row in enumerate(rows):
        value = row.get(text_key)
        if not isinstance(value, str):
            raise ValueError(f"Record {index + 1} has no string value in {text_key!r}.")
        item_id = str(row.get(id_column) or index) if id_column else str(index)
        metadata = {key: value for key, value in row.items() if key not in {id_column, text_key}}
        result.append({"id": item_id, "text": value, "metadata": metadata})
    return result


def _parse_images(payload: bytes) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        names = archive.namelist()
        manifest = next((name for name in names if PurePosixPath(name).name == "manifest.csv"), None)
        manifest_rows: dict[str, dict[str, str]] = {}
        if manifest:
            for row in csv.DictReader(io.StringIO(archive.read(manifest).decode("utf-8-sig"))):
                if row.get("path"):
                    manifest_rows[row["path"]] = row
        valid_ext = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".tif", ".tiff"}
        for name in sorted(names):
            path = PurePosixPath(name)
            if path.suffix.lower() not in valid_ext or name.endswith("/"):
                continue
            content = archive.read(name)
            row = manifest_rows.get(name, {})
            item_id = row.get("id") or str(path.with_suffix(""))
            metadata = {key: value for key, value in row.items() if key not in {"id", "path"}}
            result.append({
                "id": item_id,
                "asset_path": name,
                "asset_bytes": content.hex(),
                "metadata": metadata,
            })
    if not result:
        raise ValueError("ZIP archive contains no supported images.")
    return result


def _parse_graphs(payload: bytes) -> list[dict[str, Any]]:
    root = json.loads(payload.decode("utf-8"))
    if isinstance(root, dict) and "points" in root and "graphs" not in root:
        raise ValueError("This is a layout file. Use Import layout, or select a graph dataset JSON.")
    graphs = root.get("graphs", root) if isinstance(root, dict) else root
    if isinstance(graphs, dict) and "nodes" in graphs and "edges" in graphs:
        graphs = [graphs]
    if not isinstance(graphs, list) or not graphs:
        raise ValueError("Graph JSON must contain a non-empty graphs array.")
    result = []
    for index, entry in enumerate(graphs):
        graph = entry.get("graph", entry) if isinstance(entry, dict) else None
        if not isinstance(graph, dict) or not isinstance(graph.get("nodes"), list) or not isinstance(graph.get("edges"), list):
            raise ValueError(f"Graph {index + 1} must have nodes and edges arrays.")
        node_ids = {str(node.get("id") if isinstance(node, dict) else node) for node in graph["nodes"]}
        for edge in graph["edges"]:
            if not isinstance(edge, dict) or "source" not in edge or "target" not in edge:
                raise ValueError(f"Graph {index + 1} has an edge without source/target.")
            if str(edge["source"]) not in node_ids or str(edge["target"]) not in node_ids:
                raise ValueError(f"Graph {index + 1} has an edge referencing an unknown node.")
        inner_metadata = graph.get("metadata")
        outer_metadata = entry.get("metadata")
        if any(value is not None and not isinstance(value, dict) for value in (inner_metadata, outer_metadata)):
            raise ValueError(f"Graph {index + 1} metadata must be an object.")
        # Graph exporters may put labels and splits beside the nested graph.
        fields = {
            key: value for key, value in entry.items()
            if key not in {"id", "graph", "metadata", "dot", "nodes", "edges", "directed", "x", "y"}
            and (value is None or isinstance(value, (str, bool, int, float)))
        }
        item_id = entry.get("id", graph.get("id", index))
        result.append({
            "id": str(item_id),
            "graph": graph,
            "metadata": {**fields, **(inner_metadata or {}), **(outer_metadata or {})} if graph is not entry else outer_metadata or {},
        })
    return result
