import numpy as np
import pytest
from fastapi import BackgroundTasks, HTTPException

from webapp.backend.app import main
from webapp.backend.app.ingest import parse_upload
from webapp.backend.app.store import Store


def test_tabular_csv_explicit_and_inferred_features():
    [row] = parse_upload("tabular", "data.csv", b"id,label,feature:PC 01,feature:PC 02,meta:batch\na,7,-1,2,5\n")
    assert row == {"id": "a", "vector": [-1, 2], "feature_names": ["PC 01", "PC 02"],
                   "metadata": {"label": "7", "batch": "5"}}
    [row] = parse_upload("tabular", "data.csv", b"id,label,width,note\na,7,8.5,ok\n")
    assert row["vector"] == [8.5]
    assert row["metadata"] == {"label": "7", "note": "ok"}
    for invalid in (b"feature:x\nnan\n", b"feature:x\n1e100\n", b"id,feature:x\na,\n",
                    b"feature:x,feature:x\n1,2\n", b"id,label\n1,7\n",
                    b"id,feature:x\n1,2,3\n"):
        with pytest.raises(HTTPException) as error:
            parse_upload("tabular", "data.csv", invalid)
        assert error.value.status_code == 400


def test_tabular_row_reaches_preview_and_imste_unchanged(tmp_path, monkeypatch):
    store = Store(tmp_path)
    monkeypatch.setattr(main, "store", store)
    X = np.random.default_rng(0).normal(size=(24, 3)).astype(np.float32)
    content = "id,label,feature:a,feature:b,feature:c\n" + "".join(
        f"row-{i},{i%2}," + ",".join(map(str, row)) + "\n" for i, row in enumerate(X))
    items = parse_upload("tabular", "toy.csv", content.encode())
    dataset = store.create_dataset("Tabular demo", "tabular", items)
    item = main.get_item(dataset["id"], item_id="row-0")
    assert item["feature_names"] == ["a", "b", "c"]
    assert item["modality"] == "tabular"
    assert main.source_previews(dataset["id"], {"item_ids": ["row-0"]})[0]["vector"] == item["vector"]
    prep = main.start_preprocess(dataset["id"], BackgroundTasks(), {"vectorizer": {}})
    main._run_preprocess(prep["id"])
    assert store.preprocess(prep["id"])["status"] == "succeeded"
    np.testing.assert_array_equal(np.load(store.preprocess(prep["id"])["feature_path"]), X)
    run = main.create_run(dataset["id"], BackgroundTasks(), {
        "vectorizer": {}, "preprocess_id": prep["id"],
        "estimator": {"n_levels": 0, "n_epochs": 1, "n_msts": 1, "random_state": 3}})
    main._run_fit(run["id"])
    assert store.run(run["id"])["status"] == "succeeded", store.run(run["id"])["error"]
    assert np.load(store.run(run["id"])["coordinate_path"]).shape == (24, 2)


def test_optional_normalization_and_pca_leave_source_values_intact():
    X = np.array([[2, 0, 4], [4, 0, 1], [6, 3, 0], [9, 4, 0]], dtype=np.float32)
    dataset = {"modality": "tabular"}
    items = [{"vector": row.tolist()} for row in X]
    def run(options):
        return main._vectorize_dataset(dataset, items, main._validated_vectorizer(dataset, options), lambda _: None)
    standardized = run({"normalization": "standard"})
    np.testing.assert_allclose(standardized.mean(axis=0), 0, atol=1e-6)
    np.testing.assert_allclose(standardized.std(axis=0), 1, atol=1e-6)
    np.testing.assert_allclose(np.linalg.norm(run({"normalization": "l2"}), axis=1), 1, atol=1e-6)
    embedding = run({"normalization": "standard", "pca_dimensions": 2})
    assert embedding.shape == (4, 2) and np.isfinite(embedding).all()
    np.testing.assert_array_equal(X, run({}))
    for options in ({"normalization": "bad"}, {"pca_dimensions": -1}):
        with pytest.raises(HTTPException):
            run(options)
