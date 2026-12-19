from fastapi.testclient import TestClient

from webapp.backend.app import main
from webapp.backend.app.store import Store


def test_dataset_picker_hides_and_restores_without_deleting(tmp_path, monkeypatch):
    store = Store(tmp_path)
    monkeypatch.setattr(main, "store", store)
    sample = [{"id": "a", "text": "original", "metadata": {}}]
    image = store.create_dataset("Image example", "image", sample)
    text = store.create_dataset("Text example", "text", sample)
    base = "http://127.0.0.1:8000"
    with TestClient(main.app, base_url=base, client=("127.0.0.1", 12345)) as client:
        payload = {"dataset_ids": [image["id"]], "hidden": True}
        assert client.post("/api/datasets/picker-visibility", json=payload).status_code == 403
        def toggle(hidden):
            r = client.post("/api/datasets/picker-visibility", headers={"Origin": base},
                            json={**payload, "hidden": hidden})
            assert r.status_code == 200
            return {d["id"]: d["picker_hidden"] for d in r.json()}
        assert toggle(True) == {image["id"]: True, text["id"]: False}
        assert Store(tmp_path).dataset(image["id"])["picker_hidden"]
        assert store.items(image["id"])[0]["text"] == "original"
        assert not store.create_dataset("New upload", "image", sample)["picker_hidden"]
        assert toggle(False)[image["id"]] is False
