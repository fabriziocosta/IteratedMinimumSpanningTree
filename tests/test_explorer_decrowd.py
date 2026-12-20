from pathlib import Path

import numpy as np
import pytest
from fastapi import HTTPException

from webapp.backend.app import main
from webapp.backend.app.store import Store


def test_decrowd_setting_is_optional_and_strict_boolean():
    assert main._fit_estimator_options({})["decrowd_map"] is False
    assert main._fit_estimator_options({"decrowd_map": True})["decrowd_map"] is True
    assert next(p for p in main.estimator_parameters() if p["name"] == "decrowd_map")["kind"] == "bool"
    with pytest.raises(HTTPException, match="true or false"):
        main._fit_estimator_options({"decrowd_map": "false"})


def test_decrowd_saves_display_and_keeps_original(tmp_path, monkeypatch):
    store = Store(tmp_path)
    monkeypatch.setattr(main, "store", store)
    dataset = store.create_dataset("Tiny test", "text", [{"id": str(i), "text": str(i)} for i in range(36)])
    features = np.random.default_rng(2).normal(size=(36, 4))
    called = []
    def fake_decrowd(z, x):
        called.append(z.copy())
        np.testing.assert_array_equal(x, features)
        return z + 3
    monkeypatch.setattr(main, "decrowd_embedding", fake_decrowd)
    def fit(flag):
        run = store.create_run(dataset["id"], {"estimator": {
            "decrowd_map": flag, "device": "cpu", "n_msts": 1, "n_epochs": 2,
            "neighbor_repair": False, "random_state": 0,
        }}, "Test")
        fs = store.run_dir(run["id"]) / "features.npy"
        np.save(fs, features)
        store.update_run(run["id"], status="paused", feature_path=str(fs))
        main._run_fit(run["id"])
        run = store.run(run["id"])
        assert run["status"] == "succeeded", run["error"]
        return Path(run["coordinate_path"])
    plain = fit(False)
    before = plain.read_bytes()
    assert not called and not plain.with_name("coordinates_raw.npy").exists()
    processed = fit(True)
    assert len(called) == 1
    np.testing.assert_array_equal(np.load(processed.with_name("coordinates_raw.npy")), called[0])
    np.testing.assert_array_equal(np.load(processed), called[0] + 3)
    assert plain.read_bytes() == before
