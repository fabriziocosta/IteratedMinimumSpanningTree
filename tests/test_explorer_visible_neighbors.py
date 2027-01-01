import json

import numpy as np
import pytest
from fastapi import HTTPException
from webapp.backend.app import main
from webapp.backend.app.run_clusters import CLUSTER_COLUMN
from webapp.backend.app.store import Store


def test_neighbors_rerank_all_visible_labels_and_clusters(tmp_path, monkeypatch):
    store = Store(tmp_path)
    monkeypatch.setattr(main, "store", store)
    dataset = store.create_dataset("Filtered", "tabular", [
        {"id": str(i), "vector": [i], "metadata": {"label": "bird" if i==0 or i>=7 else "plane"}}
        for i in range(12)
    ])
    run = store.create_run(dataset["id"], {"bridge_cluster_count": 2}, "Map")
    cp = store.run_dir(run["id"]) / "coordinates.npy"
    np.save(cp, np.c_[np.arange(12), np.zeros(12)])
    np.save(cp.with_name("bridge_clusters.npy"), np.array([0 if i==0 or i>=7 else 1 for i in range(12)]))
    store.update_run(run["id"], status="succeeded", coordinate_path=str(cp))
    assert [p["id"] for p in main.neighbors(run["id"], "0", count=3)["neighbors"]] == ["1", "2", "3"]
    for column, mode, categories in [
        ("label", "include", ["bird"]), ("label", "exclude", ["plane"]),
        (CLUSTER_COLUMN, "include", ["Cluster 1"]),
    ]:
        filt = json.dumps({"column": column, "mode": mode, "categories": categories})
        result = main.neighbors(run["id"], "0", count=3, legend_filter=filt)
        assert result["legend_filtered"]
        assert [p["id"] for p in result["neighbors"]] == ["7", "8", "9"]
        assert len(main.neighbors(run["id"], "0", count=20, legend_filter=filt)["neighbors"]) == 5
        assert main.neighbors(run["id"], "1", count=3, legend_filter=filt)["neighbors"] == []
    none = json.dumps({"column":"label", "mode":"include", "categories":[]})
    assert main.neighbors(run["id"], "0", count=3, legend_filter=none)["neighbors"] == []
    with pytest.raises(HTTPException):
        main.neighbors(run["id"], "0", count=3, legend_filter="oops")
