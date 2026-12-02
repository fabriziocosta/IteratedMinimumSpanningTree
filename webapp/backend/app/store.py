"""SQLite metadata and local artifact storage for the explorer."""

from __future__ import annotations

import json
import os
import sqlite3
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
                    settings TEXT NOT NULL, feature_path TEXT, coordinate_path TEXT,
                    created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
                    FOREIGN KEY(dataset_id) REFERENCES datasets(id)
                );
                CREATE TABLE IF NOT EXISTS items (
                    dataset_id TEXT NOT NULL, ordinal INTEGER NOT NULL, item_id TEXT NOT NULL,
                    payload TEXT NOT NULL, metadata TEXT NOT NULL, preview TEXT NOT NULL,
                    PRIMARY KEY(dataset_id, ordinal), UNIQUE(dataset_id, item_id),
                    FOREIGN KEY(dataset_id) REFERENCES datasets(id)
                );
                CREATE INDEX IF NOT EXISTS items_by_id ON items(dataset_id, item_id);
            """)
            db.execute(
                "UPDATE runs SET status='failed', stage='interrupted', "
                "error='Server restarted while this run was active.' "
                "WHERE status IN ('queued', 'running')"
            )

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
                "INSERT INTO datasets VALUES (?, ?, ?, ?, ?, ?)",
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
            {"id": str(item["id"]), "metadata": item.get("metadata", {}), "preview": str(item.get("text", ""))[:48]}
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

    @staticmethod
    def _dataset_dict(row: sqlite3.Row) -> dict[str, Any]:
        return {**dict(row), "metadata_columns": json.loads(row["metadata_columns"])}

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
            with self.connect() as db:
                rows = db.execute(
                    "SELECT item_id, metadata, preview FROM items WHERE dataset_id=? ORDER BY ordinal",
                    (dataset_id,),
                ).fetchall()
            self._summary_cache[dataset_id] = [
                {"id": row["item_id"], "metadata": json.loads(row["metadata"]), "preview": row["preview"]}
                for row in rows
            ]
        return self._summary_cache[dataset_id]

    def create_run(self, dataset_id: str, settings: dict[str, Any]) -> dict[str, Any]:
        run_id = self.new_id()
        stamp = now()
        with self.connect() as db:
            db.execute(
                "INSERT INTO runs (id,dataset_id,status,progress,stage,settings,created_at,updated_at) "
                "VALUES (?,?,'queued',0,'queued',?,?,?)",
                (run_id, dataset_id, json.dumps(settings), stamp, stamp),
            )
        return self.run(run_id)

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

    def run_dir(self, run_id: str) -> Path:
        path = self.runs_dir / run_id
        path.mkdir(parents=True, exist_ok=True)
        return path
