"""Bulk cleanup must leave source datasets and retained-map inputs alone."""


import pytest
from fastapi.testclient import TestClient

from webapp.backend.app import main
from webapp.backend.app.store import Store


def seed(store):
    dataset = store.create_dataset("Example", "text", [{"id": "a", "text": "source", "metadata": {}}])
    dataset_id = dataset["id"]
    entries = [store.create_preprocess(dataset_id, {"variant": v}) for v in ("used", "path-only", "unused")]
    paths = []
    for entry in entries:
        target = store.preprocess_dir(entry["id"]) / "features.npy"
        target.write_bytes(b"feature data")
        store.update_preprocess(entry["id"], status="succeeded", feature_path=str(target))
        paths.append(target)
    run = store.create_run(dataset_id, {"preprocess_id": entries[0]["id"]}, "Saved map")
    coords = store.run_dir(run["id"]) / "coordinates.npy"
    coords.write_bytes(b"coordinates")
    store.update_run(run["id"], status="succeeded", coordinate_path=str(coords), feature_path=str(paths[1]))
    orphan = store.run_dir("e" * 32)
    (orphan / "old.npy").write_bytes(b"orphan")
    return dataset, entries, paths, run, coords, orphan


def test_cleanup_preserves_referenced_inputs_and_optionally_removes_saved_maps(tmp_path):
    store = Store(tmp_path / "workspace")
    dataset, entries, paths, run, coords, orphan = seed(store)
    outside = tmp_path / "external"
    outside.mkdir()
    (outside / "keep").write_text("keep")
    linked = store.runs_dir / ("f" * 32)
    linked.symlink_to(outside, target_is_directory=True)

    status = store.clear_embedding_cache(remove_embeddings=False)
    assert status == {"embeddings_removed": 0, "inputs_removed": 1, "folders_removed": 3, "folder_failures": 0}
    assert not orphan.exists() and not linked.is_symlink()
    assert (outside / "keep").exists()
    assert coords.exists() and paths[0].exists() and paths[1].exists()
    assert not paths[2].exists() and store.preprocess(entries[2]["id"]) is None
    assert store.run(run["id"])

    paused = store.create_preprocess(dataset["id"], {"variant": "paused"})
    store.update_preprocess(paused["id"], status="paused")
    paused_path = store.preprocess_dir(paused["id"]) / "checkpoint.npy"
    paused_path.write_bytes(b"checkpoint")
    status = store.clear_embedding_cache(remove_embeddings=True)
    assert store.preprocess(paused["id"])["status"] == "paused" and paused_path.exists()
    assert status["inputs_removed"] == 2
    assert status["embeddings_removed"] == 1
    assert status["folder_failures"] == 0
    assert not coords.exists() and not any(p.exists() for p in paths)
    assert store.run(run["id"]) is None
    assert store.dataset(dataset["id"])
    assert store.items(dataset["id"])[0]["id"] == "a"


def test_cleanup_refuses_paused_jobs_before_touching_any_artifacts(tmp_path):
    store = Store(tmp_path)
    dataset, _, paths, run, coords, _ = seed(store)
    store.update_run(run["id"], status="paused")
    with pytest.raises(ValueError, match="paused fits"):
        store.clear_embedding_cache(remove_embeddings=True)
    assert all(p.exists() for p in paths) and coords.exists()


def test_cache_endpoint_requires_local_confirmation_and_preserves_default_scope(tmp_path, monkeypatch):
    store = Store(tmp_path)
    dataset, _, paths, run, coords, _ = seed(store)
    monkeypatch.setattr(main, "store", store)
    control = main.server_control
    base = "http://127.0.0.1:8000"
    origin = {"Origin": base}
    with TestClient(main.app, base_url=base, client=("127.0.0.1", 12345)) as client:
        status = client.get("/api/server/status").json()
        assert status["cleanup_allowed"]
        payload = {"token": status["cleanup_token"], "remove_embeddings": False}
        assert client.post("/api/server/cache", json=payload).status_code == 403
        assert client.post("/api/server/cache", headers=origin, json={**payload, "token": "stale"}).status_code == 403
        assert client.post("/api/server/cache", headers=origin, json={**payload, "remove_embeddings": "yes"}).status_code == 400
        assert coords.exists() and paths[2].exists()
        control.in_flight += 1
        try:
            assert client.post("/api/server/cache", headers=origin, json=payload).status_code == 409
        finally:
            control.in_flight -= 1
        response = client.post("/api/server/cache", headers=origin, json=payload)
        assert response.status_code == 200 and response.json()["inputs_removed"] == 1
        assert coords.exists() and not paths[2].exists()
        response = client.post("/api/server/cache", headers=origin, json={**payload, "remove_embeddings": True})
        assert response.status_code == 200 and response.json()["embeddings_removed"] == 1
        assert not coords.exists() and store.dataset(dataset["id"])
