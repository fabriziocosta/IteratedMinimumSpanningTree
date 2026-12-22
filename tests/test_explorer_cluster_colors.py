from pathlib import Path

import numpy as np
from fastapi import BackgroundTasks

from webapp.backend.app import main
from webapp.backend.app.run_clusters import CLUSTER_COLUMN
from webapp.backend.app.store import Store


def test_cluster_colors_follow_point_ids_into_viewport_refits(tmp_path, monkeypatch):
    store = Store(tmp_path)
    monkeypatch.setattr(main, "store", store)
    items = [{"id": str(i), "text": "sample", "metadata": {"label": "unchanged"}} for i in range(80)]
    dataset = store.create_dataset("Synthetic", "text", items)
    estimator = dict(device="cpu", n_msts=1, n_epochs=2, mst_method="prim",
                     density_compaction=True, density_compaction_neighbors=5,
                     neighbor_repair=False, use_n_clusters=4)
    run = store.create_run(dataset["id"], {"estimator": estimator}, "With bridges")
    feature_path = store.run_dir(run["id"]) / "features.npy"
    np.save(feature_path, np.random.default_rng(6).normal(size=(80, 4)))
    store.update_run(run["id"], status="paused", feature_path=str(feature_path))
    # A saved map produced before cluster bridges were retired from Explorer.
    coordinates = np.random.default_rng(9).normal(size=(80, 2))
    coordinate_path = store.run_dir(run["id"]) / "coordinates.npy"
    np.save(coordinate_path, coordinates)
    np.save(coordinate_path.with_name("bridge_clusters.npy"), np.arange(80) % 4)
    store.update_run_settings(run["id"], {"estimator": estimator, "bridge_cluster_count": 4})
    store.update_run(run["id"], status="succeeded", coordinate_path=str(coordinate_path))
    run = store.run(run["id"])

    view = main.view_points(run["id"], limit=100)
    points = {point["id"]: point["cluster"] for point in view["points"]}
    assert set(points.values()) == {1, 2, 3, 4}
    assert all(point["metadata"] == {"label": "unchanged"} for point in view["points"])
    response = main.neighbors(run["id"], "13", count=5)
    assert response["center"]["cluster"] == points["13"]
    assert all(points[p["id"]] == p["cluster"] for p in response["neighbors"])

    subset = main.refit_viewport(run["id"], {
        "bounds": view["bounds"], "color_column": CLUSTER_COLUMN,
        "hidden_categories": ["Cluster 1"],
    }, BackgroundTasks())
    kept = subset["settings"]["viewport_refit"]["rows"]
    assert set(map(str, kept)) == {i for i, cluster in points.items() if cluster != 1}
    assert "bridge_cluster_count" not in subset["settings"]
    assert "use_n_clusters" not in subset["settings"]["estimator"]
    assert store.run(run["id"])["settings"]["estimator"]["use_n_clusters"] == 4
    assert "density_compaction" not in subset["settings"]["estimator"]
    assert "density_compaction_neighbors" not in subset["settings"]["estimator"]
    assert store.run(run["id"])["settings"]["estimator"]["density_compaction"] is True
    assert store.run(run["id"])["settings"]["estimator"]["density_compaction_neighbors"] == 5

    plain = store.create_run(dataset["id"], {"estimator": {}}, "No persisted labels")
    store.update_run(plain["id"], status="succeeded", coordinate_path=run["coordinate_path"])
    assert all("cluster" not in point for point in main.view_points(plain["id"], limit=100)["points"])
    assert Path(run["coordinate_path"]).with_name("bridge_clusters.npy").exists()
