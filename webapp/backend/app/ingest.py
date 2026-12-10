"""Small, explicit parsers for supported upload formats."""

from __future__ import annotations

import csv
import io
import json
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
) -> list[dict[str, Any]]:
    try:
        if modality == "text":
            return _parse_text(filename, payload, text_column, id_column)
        if modality == "image":
            return _parse_images(payload)
        if modality == "graph":
            return _parse_graphs(payload)
    except (ValueError, KeyError, UnicodeDecodeError, json.JSONDecodeError, zipfile.BadZipFile) as exc:
        raise HTTPException(400, f"Could not read dataset: {exc}") from exc
    raise HTTPException(400, "Modality must be text, image, or graph.")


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
