from pathlib import Path

import numpy as np
import pytest
from fastapi import HTTPException

from webapp.backend.app import main
from webapp.backend.app.store import Store


def test_amount_is_bounded_and_legacy_toggle_is_preserved():
    from webapp.backend.app.decrowding import decrowd_options
    assert main._fit_estimator_options({})["decrowd_amount"] == 0
    assert main._fit_estimator_options({"decrowd_amount": 3})["decrowd_amount"] == 3
    legacy = {"decrowd_map": True}
    assert main._fit_estimator_options(legacy)["decrowd_amount"] == 0.2
    assert legacy == {"decrowd_map": True}
    assert decrowd_options(0.2) == dict(n_neighbors=16, n_steps=12, strength=0.65)
    assert decrowd_options(1) == dict(n_neighbors=96, n_steps=16, strength=1.0)
    assert decrowd_options(3) == dict(n_neighbors=192, n_steps=32, strength=1.0)
    assert next(p for p in main.estimator_parameters() if p["name"] == "decrowd_amount")["kind"] == "float"
    for invalid in (-1, 3.1, True, "1", float("nan"), None):
        with pytest.raises(HTTPException, match="0 to 3"):
            main._fit_estimator_options({"decrowd_amount": invalid})


def test_decrowd_saves_display_and_keeps_original(tmp_path, monkeypatch):
    store = Store(tmp_path)
    monkeypatch.setattr(main, "store", store)
    dataset = store.create_dataset("Tiny test", "text", [{"id": str(i), "text": str(i)} for i in range(36)])
    features = np.random.default_rng(2).normal(size=(36, 4))
    called = []
    def fake_decrowd(z, x, **opts):
        assert opts == dict(n_neighbors=96, n_steps=16, strength=1.0)
        called.append(z.copy())
        np.testing.assert_array_equal(x, features)
        return z + 3
    monkeypatch.setattr(main, "decrowd_embedding", fake_decrowd)
    def fit(flag):
        run = store.create_run(dataset["id"], {"estimator": {
            "decrowd_amount": flag, "device": "cpu", "n_msts": 1, "n_epochs": 2,
            "neighbor_repair": False, "random_state": 0,
        }}, "Test")
        fs = store.run_dir(run["id"]) / "features.npy"
        np.save(fs, features)
        store.update_run(run["id"], status="paused", feature_path=str(fs))
        main._run_fit(run["id"])
        run = store.run(run["id"])
        assert run["status"] == "succeeded", run["error"]
        return Path(run["coordinate_path"])
    plain = fit(0)
    before = plain.read_bytes()
    assert not called and not plain.with_name("coordinates_raw.npy").exists()
    processed = fit(1)
    assert len(called) == 1
    np.testing.assert_array_equal(np.load(processed.with_name("coordinates_raw.npy")), called[0])
    np.testing.assert_array_equal(np.load(processed), called[0] + 3)
    assert plain.read_bytes() == before
