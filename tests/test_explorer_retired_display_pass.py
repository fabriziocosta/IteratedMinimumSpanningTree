from pathlib import Path

import numpy as np
import pytest
from fastapi import BackgroundTasks, HTTPException

from webapp.backend.app import main
from webapp.backend.app.store import Store


def test_retired_display_settings_are_ignored_without_mutating_history(tmp_path, monkeypatch):
    store = Store(tmp_path)
    monkeypatch.setattr(main, "store", store)
    features = np.random.default_rng(2).normal(size=(20, 4))
    dataset = store.create_dataset("Legacy map", "text", [{"id": str(i), "text": str(i)} for i in range(len(features))])
    vectorizer = main._validated_vectorizer(dataset, {})
    prep = store.create_preprocess(dataset["id"], vectorizer)
    feature_path = store.preprocess_dir(prep["id"]) / "features.npy"
    np.save(feature_path, features)
    store.update_preprocess(prep["id"], status="succeeded", feature_path=str(feature_path))
    fit = {"n_msts": 1, "n_epochs": 2, "device": "cpu", "random_state": 0, "neighbor_repair": False, "local_refinement": False}
    legacy = dict(fit, decrowd_map=True, decrowd_amount=0.25)
    request = dict(vectorizer=vectorizer, estimator=legacy, preprocess_id=prep["id"])
    saved = store.create_run(dataset["id"], request, "Saved display map")
    path = store.run_dir(saved["id"]) / "coordinates.npy"
    np.save(path, np.arange(40, dtype=np.float32).reshape(20, 2))
    old_bytes = path.read_bytes()
    store.update_run(saved["id"], status="succeeded", coordinate_path=str(path), feature_path=str(feature_path))
    assert main._fit_estimator_options(legacy) == main._fit_estimator_options(fit)
    assert not {"decrowd_map", "decrowd_amount"} & {p["name"] for p in main.estimator_parameters()}
    new = main.create_run(dataset["id"], BackgroundTasks(), request)
    main._run_fit(new["id"])
    new = store.run(new["id"])
    assert new["status"] == "succeeded", new["error"]
    assert new["settings"]["estimator"] == main._fit_estimator_options(fit)
    params = dict(new["settings"]["estimator"])
    assert params.pop("local_refinement") is False
    expected = main.IteratedMinimumSpanningTreeEmbedder(**params).fit_transform(features)
    np.testing.assert_array_equal(np.load(new["coordinate_path"]), expected.astype(np.float32))
    assert not Path(new["coordinate_path"]).with_name("coordinates_raw.npy").exists()
    assert path.read_bytes() == old_bytes
    assert store.run(saved["id"])["settings"]["estimator"] == legacy

    with pytest.raises(HTTPException) as removed:
        main.create_run(dataset["id"], BackgroundTasks(), {**request, "decrowd_cache_only": True})
    assert removed.value.status_code == 410
