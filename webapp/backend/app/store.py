"""SQLite metadata and local artifact storage for the explorer."""

from __future__ import annotations

import json
import os
import re
import shutil
import sqlite3
from threading import Lock
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


class Store:
    def __init__(self, root: Path | None = None) -> None:
        self.root = Path(root or os.environ.get("IMSTE_WEBAPP_WORKSPACE", "webapp/workspace"))
        self.datasets_dir = self.root / "datasets"
        self.runs_dir = self.root / "runs"
        self.root.mkdir(parents=True, exist_ok=True)
        self.datasets_dir.mkdir(exist_ok=True)
        self.runs_dir.mkdir(exist_ok=True)
        self.db_path = self.root / "explorer.sqlite3"
        self._summary_cache: dict[str, list[dict[str, Any]]] = {}
        self._visual_size_cache: dict[str, list[int | None]] = {}
        self._visual_size_lock = Lock()
        self._initialize()

    def connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.db_path, timeout=30)
        connection.row_factory = sqlite3.Row
        return connection

    def _initialize(self) -> None:
        with self.connect() as db:
            db.executescript("""
                PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS datasets (
                    id TEXT PRIMARY KEY, name TEXT NOT NULL, modality TEXT NOT NULL,
                    item_count INTEGER NOT NULL, metadata_columns TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS runs (
                    id TEXT PRIMARY KEY, dataset_id TEXT NOT NULL,
                    status TEXT NOT NULL, progress REAL NOT NULL DEFAULT 0,
                    stage TEXT NOT NULL DEFAULT 'queued', error TEXT,
                    settings TEXT NOT NULL, feature_path TEXT, coordinate_path TEXT, name TEXT,
                    created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
                    FOREIGN KEY(dataset_id) REFERENCES datasets(id)
                );
                CREATE TABLE IF NOT EXISTS preprocesses (
                    id TEXT PRIMARY KEY, dataset_id TEXT NOT NULL,
                    status TEXT NOT NULL, progress REAL NOT NULL DEFAULT 0,
                    stage TEXT NOT NULL DEFAULT 'queued', error TEXT,
                    settings TEXT NOT NULL, feature_path TEXT,
                    created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
                    FOREIGN KEY(dataset_id) REFERENCES datasets(id)
                );
                CREATE TABLE IF NOT EXISTS items (
                    dataset_id TEXT NOT NULL, ordinal INTEGER NOT NULL, item_id TEXT NOT NULL,
                    payload TEXT NOT NULL, metadata TEXT NOT NULL, preview TEXT NOT NULL,
                    PRIMARY KEY(dataset_id, ordinal), UNIQUE(dataset_id, item_id),
                    FOREIGN KEY(dataset_id) REFERENCES datasets(id)
                );
                CREATE TABLE IF NOT EXISTS visual_sizes (
                    dataset_id TEXT PRIMARY KEY, sizes TEXT NOT NULL,
                    FOREIGN KEY(dataset_id) REFERENCES datasets(id)
                );
                CREATE INDEX IF NOT EXISTS items_by_id ON items(dataset_id, item_id);
            """)
            db.execute(
                "UPDATE runs SET status='paused', "
                "error='Server restarted; resume this operation to continue.' "
                "WHERE status IN ('queued', 'running')"
            )
            db.execute(
                "UPDATE preprocesses SET status='paused', "
                "error='Server restarted; resume this operation to continue.' "
                "WHERE status IN ('queued', 'running')"
            )
            dataset_columns = {row["name"] for row in db.execute("PRAGMA table_info(datasets)")}
            if "picker_hidden" not in dataset_columns:
                db.execute("ALTER TABLE datasets ADD COLUMN picker_hidden INTEGER NOT NULL DEFAULT 0")
            run_columns = {row["name"] for row in db.execute("PRAGMA table_info(runs)").fetchall()}
            if "name" not in run_columns:
                db.execute("ALTER TABLE runs ADD COLUMN name TEXT")

    def new_id(self) -> str:
        return uuid.uuid4().hex

    def create_dataset(self, name: str, modality: str, items: list[dict[str, Any]]) -> dict[str, Any]:
        item_ids = [str(item["id"]) for item in items]
        if len(set(item_ids)) != len(item_ids):
            raise ValueError("Dataset item IDs must be unique.")
        dataset_id = self.new_id()
        folder = self.datasets_dir / dataset_id
        folder.mkdir(parents=True)
        stored_items = []
        for index, item in enumerate(items):
            record = dict(item)
            asset_bytes = record.pop("asset_bytes", None)
            if asset_bytes is not None:
                asset_name = Path(record["asset_path"]).name
                safe_name = f"{index}_{asset_name}"
                asset_dir = folder / "assets"
                asset_dir.mkdir(exist_ok=True)
                (asset_dir / safe_name).write_bytes(bytes.fromhex(asset_bytes))
                record["asset_path"] = safe_name
            stored_items.append(record)
        metadata = sorted({key for item in stored_items for key in item.get("metadata", {})})
        created_at = now()
        with self.connect() as db:
            db.execute(
                "INSERT INTO datasets (id, name, modality, item_count, metadata_columns, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                (dataset_id, name, modality, len(items), json.dumps(metadata), created_at),
            )
            db.executemany(
                "INSERT INTO items (dataset_id, ordinal, item_id, payload, metadata, preview) VALUES (?, ?, ?, ?, ?, ?)",
                [
                    (dataset_id, index, str(item["id"]), json.dumps(item, ensure_ascii=False),
                     json.dumps(item.get("metadata", {}), ensure_ascii=False), str(item.get("text", ""))[:48])
                    for index, item in enumerate(stored_items)
                ],
            )
        self._summary_cache[dataset_id] = [
            {"id": str(item["id"]), "metadata": item.get("metadata", {}), "preview": str(item.get("text", ""))[:48],
             **({"word_count": len(item["text"].split())} if modality == "text" and isinstance(item.get("text"), str) else {})}
            for item in stored_items
        ]
        return self.dataset(dataset_id)

    def dataset(self, dataset_id: str) -> dict[str, Any] | None:
        with self.connect() as db:
            row = db.execute("SELECT * FROM datasets WHERE id=?", (dataset_id,)).fetchone()
        return self._dataset_dict(row) if row else None

    def datasets(self) -> list[dict[str, Any]]:
        with self.connect() as db:
            rows = db.execute("SELECT * FROM datasets ORDER BY created_at DESC").fetchall()
        return [self._dataset_dict(row) for row in rows]

    def set_dataset_picker_hidden(self, dataset_ids: list[str], hidden: bool) -> None:
        with self.connect() as db:
            db.executemany("UPDATE datasets SET picker_hidden=? WHERE id=?",
                           ((int(hidden), i) for i in dataset_ids))

    @staticmethod
    def _dataset_dict(row: sqlite3.Row) -> dict[str, Any]:
        return {**dict(row), "metadata_columns": json.loads(row["metadata_columns"]),
                "picker_hidden": bool(row["picker_hidden"])}

    def items(self, dataset_id: str) -> list[dict[str, Any]]:
        with self.connect() as db:
            rows = db.execute("SELECT payload FROM items WHERE dataset_id=? ORDER BY ordinal", (dataset_id,)).fetchall()
        return [json.loads(row["payload"]) for row in rows]

    def item(self, dataset_id: str, item_id: str) -> dict[str, Any] | None:
        with self.connect() as db:
            row = db.execute(
                "SELECT payload FROM items WHERE dataset_id=? AND item_id=?", (dataset_id, item_id)
            ).fetchone()
        return json.loads(row["payload"]) if row else None

    def item_ids(self, dataset_id: str) -> list[str]:
        with self.connect() as db:
            rows = db.execute("SELECT item_id FROM items WHERE dataset_id=? ORDER BY ordinal", (dataset_id,)).fetchall()
        return [row["item_id"] for row in rows]

    def summaries(self, dataset_id: str) -> list[dict[str, Any]]:
        if dataset_id not in self._summary_cache:
            dataset = self.dataset(dataset_id)
            include_text = dataset is not None and dataset["modality"] == "text"
            columns = "item_id, metadata, preview" + (", payload" if include_text else "")
            summaries = []
            with self.connect() as db:
                # Stream full documents only on the first read of an existing text dataset.
                for row in db.execute(f"SELECT {columns} FROM items WHERE dataset_id=? ORDER BY ordinal", (dataset_id,)):
                    summary = {"id": row["item_id"], "metadata": json.loads(row["metadata"]), "preview": row["preview"]}
                    if include_text and isinstance(text := json.loads(row["payload"]).get("text"), str):
                        summary["word_count"] = len(text.split())
                    summaries.append(summary)
            self._summary_cache[dataset_id] = summaries
        return self._summary_cache[dataset_id]

    def visual_sizes(self, dataset_id: str, modality: str) -> list[int | None]:
        """Measure original image area or graph size once, in dataset row order."""
        if modality not in {"image", "graph"}:
            return []
        with self._visual_size_lock:
            if dataset_id in self._visual_size_cache:
                return self._visual_size_cache[dataset_id]
            with self.connect() as db:
                cached = db.execute("SELECT sizes FROM visual_sizes WHERE dataset_id=?", (dataset_id,)).fetchone()
                if cached:
                    sizes = json.loads(cached["sizes"])
                else:
                    sizes = [
                        self._visual_size(dataset_id, modality, json.loads(row["payload"]))
                        for row in db.execute(
                            "SELECT payload FROM items WHERE dataset_id=? ORDER BY ordinal", (dataset_id,),
                        )
                    ]
                    db.execute(
                        "INSERT OR REPLACE INTO visual_sizes SELECT id, ? FROM datasets WHERE id=?",
                        (json.dumps(sizes), dataset_id),
                    )
            self._visual_size_cache[dataset_id] = sizes
            return sizes

    def _visual_size(self, dataset_id: str, modality: str, item: dict[str, Any]) -> int | None:
        if modality == "graph":
            graph = item.get("graph")
            if isinstance(graph, dict) and isinstance(graph.get("nodes"), list) and isinstance(graph.get("edges"), list):
                return len(graph["nodes"]) + len(graph["edges"])
            return None
        from PIL import Image

        name = item.get("asset_path")
        if not isinstance(name, str) or not name or Path(name).name != name:
            return None
        try:
            # Header only: neither decode the image nor use its feature-vector canvas.
            with Image.open(self.datasets_dir / dataset_id / "assets" / name) as image:
                return image.width * image.height
        except (OSError, ValueError, Image.DecompressionBombError):
            return None

    def create_run(self, dataset_id: str, settings: dict[str, Any], name: str) -> dict[str, Any]:
        run_id = self.new_id()
        stamp = now()
        with self.connect() as db:
            db.execute(
                "INSERT INTO runs (id,dataset_id,status,progress,stage,settings,created_at,updated_at,name) "
                "VALUES (?,?,'queued',0,'queued',?,?,?,?)",
                (run_id, dataset_id, json.dumps(settings), stamp, stamp, name),
            )
        return self.run(run_id)

    def create_preprocess(self, dataset_id: str, settings: dict[str, Any]) -> dict[str, Any]:
        preprocess_id = self.new_id()
        stamp = now()
        with self.connect() as db:
            db.execute(
                "INSERT INTO preprocesses (id,dataset_id,status,progress,stage,settings,created_at,updated_at) "
                "VALUES (?,?,'queued',0,'queued',?,?,?)",
                (preprocess_id, dataset_id, json.dumps(settings, sort_keys=True), stamp, stamp),
            )
        return self.preprocess(preprocess_id)

    def saved_preprocesses(self, dataset_id: str) -> list[dict[str, Any]]:
        """List reusable feature sets, excluding unfinished jobs and missing artifacts."""
        with self.connect() as db:
            rows = db.execute(
                "SELECT id,dataset_id,status,progress,stage,settings,created_at,updated_at,feature_path "
                "FROM preprocesses WHERE dataset_id=? AND status='succeeded' ORDER BY updated_at DESC,id",
                (dataset_id,),
            ).fetchall()
        results = []
        for row in rows:
            item = dict(row)
            path = item.pop("feature_path")
            if not path or not Path(path).is_file():
                continue
            item["settings"] = json.loads(item["settings"])
            results.append(item)
        return results

    def find_cached_preprocess(self, dataset_id: str, settings: dict[str, Any]) -> dict[str, Any] | None:
        encoded = json.dumps(settings, sort_keys=True)
        with self.connect() as db:
            row = db.execute(
                "SELECT id FROM preprocesses WHERE dataset_id=? AND settings=? AND status='succeeded' "
                "ORDER BY updated_at DESC LIMIT 1",
                (dataset_id, encoded),
            ).fetchone()
        return self.preprocess(row["id"]) if row else None

    def update_preprocess(self, preprocess_id: str, **fields: Any) -> None:
        if not fields:
            return
        allowed = {"status", "progress", "stage", "error", "feature_path"}
        if set(fields) - allowed:
            raise ValueError("Unsupported preprocessing field")
        fields["updated_at"] = now()
        assignments = ", ".join(f"{field}=?" for field in fields)
        with self.connect() as db:
            db.execute(
                f"UPDATE preprocesses SET {assignments} WHERE id=?",
                (*fields.values(), preprocess_id),
            )

    def preprocess(self, preprocess_id: str) -> dict[str, Any] | None:
        with self.connect() as db:
            row = db.execute("SELECT * FROM preprocesses WHERE id=?", (preprocess_id,)).fetchone()
        if not row:
            return None
        result = dict(row)
        result["settings"] = json.loads(result["settings"])
        return result

    def preprocess_dir(self, preprocess_id: str) -> Path:
        path = self.runs_dir / "preprocessed" / preprocess_id
        path.mkdir(parents=True, exist_ok=True)
        return path

    def update_run(self, run_id: str, **fields: Any) -> None:
        if not fields:
            return
        allowed = {"status", "progress", "stage", "error", "feature_path", "coordinate_path"}
        if set(fields) - allowed:
            raise ValueError("Unsupported run field")
        fields["updated_at"] = now()
        assignments = ", ".join(f"{field}=?" for field in fields)
        with self.connect() as db:
            db.execute(
                f"UPDATE runs SET {assignments} WHERE id=?",
                (*fields.values(), run_id),
            )

    def update_run_settings(self, run_id: str, settings: dict[str, Any]) -> None:
        with self.connect() as db:
            db.execute(
                "UPDATE runs SET settings=?, updated_at=? WHERE id=?",
                (json.dumps(settings, ensure_ascii=False), now(), run_id),
            )

    def run(self, run_id: str) -> dict[str, Any] | None:
        with self.connect() as db:
            row = db.execute("SELECT * FROM runs WHERE id=?", (run_id,)).fetchone()
        if not row:
            return None
        result = dict(row)
        result["settings"] = json.loads(result["settings"])
        return result

    def runs(self, dataset_id: str) -> list[dict[str, Any]]:
        with self.connect() as db:
            rows = db.execute(
                "SELECT id FROM runs WHERE dataset_id=? ORDER BY created_at DESC", (dataset_id,)
            ).fetchall()
        return [self.run(row["id"]) for row in rows]

    def delete_run(self, run_id: str) -> dict[str, Any] | None:
        record = self.run(run_id)
        if not record:
            return None
        if record["status"] in {"queued", "running", "paused", "stopping"}:
            raise ValueError("Stop or finish this embedding before deleting it.")
        with self.connect() as db:
            db.execute("DELETE FROM runs WHERE id=?", (run_id,))
        return record

    def clear_embedding_cache(self, *, remove_embeddings: bool) -> dict[str, int]:
        """Clear local derived artifacts without removing any source datasets."""
        prep_root = self.runs_dir / "preprocessed"
        root_abs, prep_abs = map(lambda p: Path(os.path.abspath(p)), (self.runs_dir, prep_root))
        if self.runs_dir.is_symlink() or prep_root.is_symlink():
            raise ValueError("Cannot clean embedding folders redirected by symbolic links.")

        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            runs = db.execute("SELECT id,status,settings,feature_path,coordinate_path FROM runs").fetchall()
            prep = db.execute("SELECT id,status FROM preprocesses").fetchall()
            active = {"queued", "running", "stopping"}
            if any(row["status"] in active for row in (*runs, *prep)):
                raise ValueError("Stop or finish active jobs before clearing the cache.")
            if remove_embeddings and any(row["status"] == "paused" for row in runs):
                raise ValueError("Stop or finish paused fits before deleting saved embeddings.")

            keep_runs = set()
            keep_prep = {row["id"] for row in prep if row["status"] == "paused"}
            if not remove_embeddings:
                for row in runs:
                    keep_runs.add(row["id"])
                    prep_id = json.loads(row["settings"]).get("preprocess_id")
                    if isinstance(prep_id, str):
                        keep_prep.add(prep_id)
                    for key in ("feature_path", "coordinate_path"):
                        if row[key]:
                            path = Path(os.path.abspath(row[key]))
                            if path.is_relative_to(prep_abs):
                                keep_prep.update(path.relative_to(prep_abs).parts[:1])
                            elif path.is_relative_to(root_abs):
                                keep_runs.update(path.relative_to(root_abs).parts[:1])
            doomed_prep = [row["id"] for row in prep if row["id"] not in keep_prep]
            db.executemany("DELETE FROM preprocesses WHERE id=?", ((i,) for i in doomed_prep))
            removed_embeddings = sum(row["status"] == "succeeded" for row in runs) if remove_embeddings else 0
            if remove_embeddings:
                db.execute("DELETE FROM runs")
            db.execute("DELETE FROM visual_sizes")

        self._summary_cache.clear()
        with self._visual_size_lock:
            self._visual_size_cache.clear()

        failures, folders = 0, 0
        for root, keep in ((self.runs_dir, keep_runs), (prep_root, keep_prep)):
            if not root.is_dir():
                continue
            try:
                entries = list(root.iterdir())
            except OSError:
                failures += 1
                continue
            for path in entries:
                # Only generated UUID slots, never arbitrary files or linked contents.
                if path.name in keep or not re.fullmatch(r"[0-9a-f]{32}", path.name):
                    continue
                try:
                    if path.is_symlink():
                        path.unlink()
                    elif path.is_dir():
                        shutil.rmtree(path)
                    else:
                        continue
                    folders += 1
                except FileNotFoundError:
                    pass
                except OSError:
                    failures += 1
        return {"embeddings_removed": removed_embeddings, "inputs_removed": len(doomed_prep),
                "folders_removed": folders, "folder_failures": failures}

    def delete_dataset(self, dataset_id: str) -> dict[str, Any] | None:
        if not self.dataset(dataset_id):
            return None
        with self.connect() as db:
            runs = db.execute("SELECT id,status FROM runs WHERE dataset_id=?", (dataset_id,)).fetchall()
            preprocesses = db.execute("SELECT id,status FROM preprocesses WHERE dataset_id=?", (dataset_id,)).fetchall()
            if any(row["status"] in {"queued", "running", "paused", "stopping"} for row in [*runs, *preprocesses]):
                raise ValueError("Stop or finish active operations before deleting this dataset.")
            db.execute("DELETE FROM runs WHERE dataset_id=?", (dataset_id,))
            db.execute("DELETE FROM preprocesses WHERE dataset_id=?", (dataset_id,))
            db.execute("DELETE FROM items WHERE dataset_id=?", (dataset_id,))
            db.execute("DELETE FROM visual_sizes WHERE dataset_id=?", (dataset_id,))
            db.execute("DELETE FROM datasets WHERE id=?", (dataset_id,))
        self._summary_cache.pop(dataset_id, None)
        with self._visual_size_lock:
            self._visual_size_cache.pop(dataset_id, None)
        return {"run_ids": [row["id"] for row in runs], "preprocess_ids": [row["id"] for row in preprocesses]}

    def run_dir(self, run_id: str) -> Path:
        path = self.runs_dir / run_id
        path.mkdir(parents=True, exist_ok=True)
        return path
