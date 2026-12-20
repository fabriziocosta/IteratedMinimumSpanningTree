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
    def fake_decrowd(z, x, progress_callback=None, **opts):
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


def test_amount_changes_reuse_raw_coordinates_not_previous_display(tmp_path, monkeypatch):
    from fastapi import BackgroundTasks

    store = Store(tmp_path)
    monkeypatch.setattr(main, "store", store)
    dataset = store.create_dataset("Fit cache", "text", [{"id": str(i), "text": str(i)} for i in range(20)])
    did = dataset["id"]
    vectorizer = main._validated_vectorizer(dataset, {})
    preprocess = store.create_preprocess(did, vectorizer)
    path = store.preprocess_dir(preprocess["id"]) / "features.npy"
    np.save(path, np.arange(60, dtype=np.float32).reshape(20, 3))
    store.update_preprocess(preprocess["id"], status="succeeded", feature_path=str(path))

    common = dict(preprocess_id=preprocess["id"], vectorizer=vectorizer, target_column=None)
    original = np.arange(40, dtype=np.float32).reshape(20, 2)
    base = store.create_run(did, {**common, "estimator": {"n_epochs": 10}}, "Original")
    original_path = store.run_dir(base["id"]) / "coordinates.npy"
    np.save(original_path, original)
    store.update_run(base["id"], status="succeeded", feature_path=str(path), coordinate_path=str(original_path))

    def must_not_fit(*args, **kwargs):
        pytest.fail("Embedding was fitted again")
    monkeypatch.setattr(main, "IteratedMinimumSpanningTreeEmbedder", must_not_fit)

    def fake_decrowd(z, x, progress_callback=None, **opts):
        np.testing.assert_array_equal(z, original)
        assert x.shape == (20, 3)
        return z + opts["n_neighbors"]
    monkeypatch.setattr(main, "decrowd_embedding", fake_decrowd)

    def adjust(source, amount, n_epochs=10):
        return main.create_run(did, BackgroundTasks(), {
            **common, "estimator": {"n_epochs": n_epochs, "decrowd_amount": amount},
            "reuse_base_run_id": source,
        })

    one = adjust(base["id"], 1)
    assert one["settings"]["decrowd_cache_source"] == base["id"]
    main._run_fit(one["id"])
    one = store.run(one["id"])
    assert one["status"] == "succeeded", one["error"]
    assert one["settings"]["base_fit_reused"] is True
    np.testing.assert_array_equal(np.load(one["coordinate_path"]), original + 96)

    two = adjust(one["id"], 2)
    main._run_fit(two["id"])
    two = store.run(two["id"])
    assert two["status"] == "succeeded", two["error"]
    np.testing.assert_array_equal(np.load(two["coordinate_path"]), original + 144)
    np.testing.assert_array_equal(np.load(one["coordinate_path"]), original + 96)

    zero = adjust(two["id"], 0)
    main._run_fit(zero["id"])
    zero = store.run(zero["id"])
    assert zero["status"] == "succeeded", zero["error"]
    assert Path(zero["coordinate_path"]).read_bytes() == original_path.read_bytes()
    fresh = adjust(two["id"], 1, n_epochs=20)
    assert "decrowd_cache_source" not in fresh["settings"]


def test_preview_binary_and_exact_reuse_are_scoped_to_the_original_fit(tmp_path, monkeypatch):
    from fastapi import BackgroundTasks

    store = Store(tmp_path)
    monkeypatch.setattr(main, "store", store)
    dataset = store.create_dataset("Slider", "text", [{"id": str(i), "text": str(i)} for i in range(12)])
    did = dataset["id"]
    vectorizer = main._validated_vectorizer(dataset, {})
    prep = store.create_preprocess(did, vectorizer)
    features = store.preprocess_dir(prep["id"]) / "features.npy"
    np.save(features, np.ones((12, 3), dtype=np.float32))
    store.update_preprocess(prep["id"], status="succeeded", feature_path=str(features))
    common = dict(preprocess_id=prep["id"], vectorizer=vectorizer, target_column=None)
    positions = np.arange(24, dtype=np.float32).reshape(12, 2)
    def saved(offset):
        result = store.create_run(did, {**common, "estimator": {"n_epochs": 10}}, "Full fit")
        path = store.run_dir(result["id"]) / "coordinates.npy"
        np.save(path, positions + offset)
        store.update_run(result["id"], status="succeeded", feature_path=str(features), coordinate_path=str(path))
        return store.run(result["id"])

    base = saved(0)
    independent = saved(100)
    def adjust(source, amount, epochs=10):
        task = BackgroundTasks()
        result = main.create_run(did, task, {
            **common, "estimator": {"n_epochs": epochs, "decrowd_amount": amount},
            "reuse_base_run_id": source["id"], "decrowd_cache_only": True,
        })
        return result, task

    def fake_decrowd(z, features=None, progress_callback=None, **opts):
        if progress_callback:
            progress_callback(4, opts["n_steps"])
            running = next(row for row in store.runs(did) if row["status"] == "running")
            assert running["progress"] == pytest.approx(.999 * 4 / opts["n_steps"])
            assert running["stage"] == f"De-crowding step 4 of {opts['n_steps']}"
        return z + opts["n_neighbors"]
    monkeypatch.setattr(main, "decrowd_embedding", fake_decrowd)
    preview = main.decrowd_preview(base["id"])
    values = np.frombuffer(preview.body, dtype="<f4").reshape(2, 12, 2)
    np.testing.assert_array_equal(values, [positions, positions + 8])
    assert preview.headers["x-decrowd-anchor"] == "1"
    assert main.view_points(base["id"], xmin=5, xmax=12, ymin=0, ymax=24, limit=20)["points"][0]["row"] == 3

    one, pending = adjust(base, 1)
    assert len(pending.tasks) == 1
    main._run_fit(one["id"])
    one = store.run(one["id"])
    assert one["settings"]["decrowd_root"] == base["id"]
    preview = main.decrowd_preview(base["id"])
    np.testing.assert_array_equal(np.frombuffer(preview.body, dtype="<f4").reshape(2, 12, 2),
                                  [positions, positions + 96])
    restore, no_work = adjust(one, 0)
    assert restore["id"] == base["id"] and not no_work.tasks
    again, no_work = adjust(restore, 1)
    assert again["id"] == one["id"] and not no_work.tasks
    different, pending = adjust(independent, 1)
    assert different["id"] != one["id"] and len(pending.tasks) == 1
    with pytest.raises(HTTPException) as error:
        adjust(one, 2, epochs=11)
    assert error.value.status_code == 409


def test_slider_cannot_silently_refit_if_cache_disappears(tmp_path, monkeypatch):
    store = Store(tmp_path)
    monkeypatch.setattr(main, "store", store)
    dataset = store.create_dataset("Missing cache", "text", [{"id": str(i), "text": str(i)} for i in range(3)])
    queued = store.create_run(dataset["id"], {"decrowd_cache_source": "deleted", "decrowd_cache_only": True}, "Slider")
    monkeypatch.setattr(main, "IteratedMinimumSpanningTreeEmbedder", lambda **opts: pytest.fail("Unexpected full fit"))
    main._run_fit(queued["id"])
    failed = store.run(queued["id"])
    assert failed["status"] == "failed" and "original fit" in failed["error"]
