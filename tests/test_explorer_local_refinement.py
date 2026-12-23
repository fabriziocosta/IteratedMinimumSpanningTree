import numpy as np
import pytest
from fastapi import BackgroundTasks, HTTPException
from scipy.sparse import csr_matrix

from webapp.backend.app import main
from webapp.backend.app.local_refinement import refine_local_map
from webapp.backend.app.store import Store


def test_refinement_is_a_default_on_explorer_setting_outside_the_presets():
    assert all(main._fit_estimator_options({}, modality)["local_refinement"]
               for modality in ("image", "text", "graph", "tabular"))
    assert all("local_refinement" not in preset["estimator"] for preset in main.fit_emphasis())
    assert main._fit_estimator_options({"local_refinement": False})["local_refinement"] is False
    for value in (None, 0, "false"):
        with pytest.raises(HTTPException, match="local_refinement"):
            main._fit_estimator_options({"local_refinement": value})


def test_real_sparse_refinement_is_finite_and_reports_progress():
    x = np.random.default_rng(42).normal(size=(32, 5))
    x[x < 0] = 0
    before = x[:, :2].copy()
    events = []
    result = refine_local_map(csr_matrix(x), before, seed=42, report=lambda _, progress: events.append(progress))
    assert result.shape == before.shape and np.isfinite(result).all()
    np.testing.assert_array_equal(before, x[:, :2])
    assert not np.allclose(result, before)
    assert events == sorted(events) and events[0] == 0 and events[-1] == pytest.approx(1)
    assert refine_local_map(x[:3], before[:3], seed=42, report=lambda *_: None) is None


def test_explorer_saves_refined_and_plain_coordinates_as_separate_runs(tmp_path, monkeypatch):
    store = Store(tmp_path)
    monkeypatch.setattr(main, "store", store)
    x = np.random.default_rng(9).normal(size=(32, 4))
    dataset = store.create_dataset("Refinement smoke test", "tabular",
                                   [{"id": str(i), "vector": row.tolist()} for i, row in enumerate(x)])
    prep = main.start_preprocess(dataset["id"], BackgroundTasks(), {"vectorizer": {}})
    main._run_preprocess(prep["id"])

    def fit(extra):
        run = main.create_run(dataset["id"], BackgroundTasks(), {
            "preprocess_id": prep["id"],
            "estimator": {"n_msts": 1, "n_epochs": 4, "n_levels": 0, "random_state": 42, **extra},
        })
        main._run_fit(run["id"])
        result = store.run(run["id"])
        assert result["status"] == "succeeded", result["error"]
        return result

    plain = fit({"local_refinement": False})
    original = np.load(plain["coordinate_path"])
    hybrid = fit({})
    assert hybrid["settings"]["local_refinement_result"]["applied"]
    assert hybrid["settings"]["local_refinement_result"]["seconds"] > 0
    assert "local_refinement_result" not in plain["settings"]
    assert plain["feature_path"] == hybrid["feature_path"]
    assert not np.allclose(original, np.load(hybrid["coordinate_path"]))
    np.testing.assert_array_equal(np.load(plain["coordinate_path"]), original)
