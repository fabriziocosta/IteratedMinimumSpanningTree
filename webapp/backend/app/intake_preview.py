"""Inspect user-selected uploads without creating datasets or extracting archives."""
from __future__ import annotations

import base64
import csv
import io
import json
import math
import tarfile
import zipfile
from pathlib import PurePosixPath

TEXT = {".txt", ".md", ".tex"}
IMAGE = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".tif", ".tiff"}
ID_NAMES = ("id", "item_id", "document_id", "doc_id", "identifier", "filename")
LABEL_NAMES = ("label", "labels", "class", "category", "target", "cell_type")
TEXT_NAMES = ("text", "document", "content", "body", "abstract", "description")


def _clean_name(name):
    return name.strip().lower().replace(" ", "_").replace("-", "_")


def _suggest(columns, names):
    normalized = {_clean_name(col): col for col in columns}
    return [normalized[name] for name in names if name in normalized]


def _short(value):
    return str(value)[:160] if value is not None else ""


def _records_preview(columns, samples, count):
    if not columns or not count:
        raise ValueError("No records found.")
    ids = _suggest(columns, ID_NAMES)
    labels = _suggest(columns, LABEL_NAMES)
    texts = _suggest(columns, TEXT_NAMES)
    reserved = set(ids + labels + _suggest(columns, ("name", "split", "title")))
    def numeric(values):
        try:
            return all(value != "" and value is not None and math.isfinite(float(value)) for value in values)
        except (TypeError, ValueError):
            return False
    numeric_columns = [c for c in columns if c not in reserved and numeric([row.get(c) for row in samples])]
    text_candidates = [c for c in columns if c not in reserved and c not in numeric_columns
                       and all(isinstance(row.get(c), str) for row in samples)]
    kind = "text" if texts or not numeric_columns else "tabular"
    text_column = texts[0] if len(texts) == 1 else text_candidates[0] if not texts and len(text_candidates) == 1 else ""
    return {"modality": kind, "count": count, "columns": columns,
            "samples": [{c: _short(row.get(c)) for c in columns[:10]} for row in samples[:4]],
            "text_column": text_column, "id_column": ids[0] if len(ids) == 1 else "",
            "label_column": labels[0] if len(labels) == 1 else "",
            "ambiguous": (["text"] if kind == "text" and (len(texts) > 1 or not text_column) else [])
            + (["id"] if len(ids) > 1 else []) + (["label"] if len(labels) > 1 else []),
            "alternatives": ["text", "tabular"] if numeric_columns and text_candidates else [kind]}


def _archive_preview(names):
    text, image = [], []
    for name in names:
        path = PurePosixPath(name)
        if any(part.startswith(".") or part == "__MACOSX" for part in path.parts):
            continue
        suffix = path.suffix.lower()
        if suffix in TEXT: text.append(str(path))
        elif suffix in IMAGE: image.append(str(path))
    if not text and not image:
        raise ValueError("Archive contains no supported images or text documents.")
    modality = "image" if len(image) > len(text) else "text"
    selected = image if modality == "image" else text
    return {"modality": modality, "count": len(selected), "columns": [], "files": selected[:4],
            "counts": {"image": len(image), "text": len(text)},
            "alternatives": [kind for kind, items in [("text", text), ("image", image)] if items],
            "ambiguous": ["modality"] if text and image else []}


def inspect_upload(filename, file):
    """Read a bounded sample and report counts/column suggestions for supported formats."""
    lower = filename.lower()
    file.seek(0)
    if lower.endswith(".zip"):
        with zipfile.ZipFile(file) as archive:
            result = _archive_preview(info.filename for info in archive.infolist() if not info.is_dir())
            if result["modality"] == "image":
                from PIL import Image
                thumbnails = []
                for name in result["files"]:
                    try:
                        info = archive.getinfo(name)
                        if info.file_size > 8 * 1024**2:
                            continue
                        with Image.open(io.BytesIO(archive.read(info))) as image:
                            if image.width * image.height > 25_000_000:
                                continue
                            image.thumbnail((96, 96))
                            output = io.BytesIO()
                            image.convert("RGB").save(output, format="PNG")
                            thumbnails.append("data:image/png;base64," + base64.b64encode(output.getvalue()).decode("ascii"))
                    except (OSError, ValueError, Image.DecompressionBombError):
                        continue
                result["thumbnails"] = thumbnails
            return result
    if lower.endswith((".tgz", ".tar.gz")):
        with tarfile.open(fileobj=file, mode="r:gz") as archive:
            names = []
            total = 0
            for member in archive:
                if member.isfile():
                    names.append(member.name)
                    total += member.size
                    if len(names) > 25000 or total > 120 * 1024**2:
                        raise ValueError("Archive exceeds the supported corpus size.")
            return _archive_preview(names)
    suffix = PurePosixPath(lower).suffix
    if suffix in TEXT:
        snippet = file.read(512).decode("utf-8-sig", errors="replace")
        return {"modality": "text", "count": 1, "columns": [], "files": [filename],
                "samples": [{"text": snippet[:160]}], "alternatives": ["text"], "ambiguous": []}
    if suffix == ".csv":
        # Read only four records into memory, but count rows for the preview.
        csv.field_size_limit(max(csv.field_size_limit(), 16 * 1024 * 1024))
        wrapper = io.TextIOWrapper(file, encoding="utf-8-sig", newline="")
        try:
            reader = csv.DictReader(wrapper)
            columns = reader.fieldnames or []
            samples, count = [], 0
            for row in reader:
                if count < 4: samples.append(row)
                count += 1
            return _records_preview(columns, samples, count)
        finally:
            wrapper.detach()
    if suffix == ".json":
        root = json.load(file)
        if isinstance(root, dict) and root.get("format") == "imste-layout-v1":
            points = root.get("points", [])
            return {"modality": "layout", "count": len(points), "columns": [], "files": [str(p.get("id", "")) for p in points[:4]],
                    "alternatives": ["layout"], "ambiguous": []}
        rows = root.get("graphs", root.get("items", root)) if isinstance(root, dict) else root
        if isinstance(rows, dict) and "nodes" in rows and "edges" in rows:
            rows = [rows]
        if not isinstance(rows, list) or not rows or not isinstance(rows[0], dict):
            raise ValueError("JSON needs a list of records or graphs.")
        graph_samples = [row.get("graph", row) for row in rows[:4] if isinstance(row, dict)]
        if graph_samples and all(isinstance(graph, dict) and "nodes" in graph and "edges" in graph for graph in graph_samples):
            return {"modality": "graph", "count": len(rows), "columns": [],
                    "samples": [{"ID": str(row.get("id", graph.get("id", f"Graph {i+1}"))),
                                 "Nodes": str(len(graph["nodes"])), "Edges": str(len(graph["edges"]))}
                                for i, (row, graph) in enumerate(zip(rows[:4], graph_samples))],
                    "alternatives": ["graph"], "ambiguous": []}
        result = _records_preview(list(rows[0]), rows[:4], len(rows))
        result["modality"] = "text"
        result["alternatives"] = ["text"]
        if not result["text_column"] and "text" not in result["ambiguous"]:
            result["ambiguous"].append("text")
        return result
    raise ValueError("Choose a supported CSV, JSON, text document, or archive.")
