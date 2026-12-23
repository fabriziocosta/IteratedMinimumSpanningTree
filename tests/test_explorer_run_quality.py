import numpy as np
from fastapi.testclient import TestClient
from scipy.sparse import csr_matrix

from webapp.backend.app import main
from webapp.backend.app.run_quality import MAX_ROWS, _panel, evaluate_run_quality
from webapp.backend.app.store import Store


def three_groups():
    x = np.column_stack((np.repeat([0., 3., 10.], 12) + np.tile(np.linspace(0, .3, 12), 3), np.zeros(36)))
    return x, np.repeat(["a", "b", "c"], 12)


def test_same_geometry_has_no_false_neighbors_and_full_hierarchy_and_accuracy():
    x, labels = three_groups()
    for features in (x, csr_matrix(x)):
        same = evaluate_run_quality(features, x, labels)
        assert same["hierarchy"] == 1 and same["informative_triplets"] == 1
        assert same["false_neighbor_rate"] == 0 and same["neighbor_links"] == 360
        assert same["knn_balanced_accuracy"] == 1
    folded = x[np.tile(np.arange(12), 3)]
    scored = evaluate_run_quality(x, folded, labels)
    assert scored["hierarchy"] == .5  # all map merges tied
    assert scored["false_neighbor_rate"] > 0
    assert scored["knn_balanced_accuracy"] < .5


def test_label_free_and_missing_source_scores_are_independent():
    x, labels = three_groups()
    without_classes = evaluate_run_quality(x, x)
    assert without_classes["false_neighbor_rate"] == 0
    assert without_classes["hierarchy"] is None and without_classes["knn_balanced_accuracy"] is None
    imported = evaluate_run_quality(None, x, labels)
    assert imported["false_neighbor_rate"] is None and imported["hierarchy"] is None
    assert imported["knn_balanced_accuracy"] == 1
    single_point = evaluate_run_quality(x[:1], x[:1], labels[:1])
    assert single_point["false_neighbor_rate"] is None and single_point["knn_balanced_accuracy"] is None


def test_large_panel_is_bounded_repeatable_and_keeps_rare_labels():
    labels = np.array(["a"] * 5000 + ["b"])
    rows = _panel(len(labels), labels)
    assert len(rows) == MAX_ROWS and rows[-1] == 5000
    np.testing.assert_array_equal(rows, _panel(len(labels), labels))


def test_completed_quality_route_chooses_classes_and_keeps_viewport_rows_aligned(tmp_path, monkeypatch):
    store = Store(tmp_path)
    monkeypatch.setattr(main, "store", store)
    x, labels = three_groups()
    dataset = store.create_dataset("Example", "text", [
        {"id": str(i), "text": "example", "metadata": {"Class": label, "unique": str(i)}}
        for i, label in enumerate(labels)
    ])
    run = store.create_run(dataset["id"], {"viewport_refit": {"rows": list(range(1, len(x), 2))}}, "Refit")
    client = TestClient(main.app)
    endpoint = f"/api/runs/{run['id']}/quality"
    assert client.get(endpoint).status_code == 409
    work = store.run_dir(run["id"])
    cp, fp = work / "coordinates.npy", work / "features.npy"
    np.save(cp, x[1::2])
    np.save(fp, x[1::2])
    store.update_run(run["id"], status="succeeded", coordinate_path=str(cp), feature_path=str(fp))
    assert client.get(endpoint, params={"column": "nonexistent"}).status_code == 400
    result = client.get(endpoint).json()
    assert result["label_column"] == "Class" and result["sample_rows"] == 18
    assert result["hierarchy"] == result["knn_balanced_accuracy"] == 1
    assert result["false_neighbor_rate"] == 0
    custom = client.get(endpoint, params={"column": "unique"}).json()
    assert custom["label_column"] == "unique" and custom["knn_balanced_accuracy"] is None
    assert custom["false_neighbor_rate"] == 0
