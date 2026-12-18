from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pytest
from fastapi import BackgroundTasks, HTTPException
from scipy.sparse import csr_matrix

from webapp.backend.app import main
from webapp.backend.app.recall_refinement import _feature_neighbours, refine_recall
from webapp.backend.app.store import Store


def test_feature_neighbours_are_exact_and_exclude_self_with_duplicates():
    X = np.repeat(np.arange(6)[:, None], 15, axis=0).astype(float)
    for matrix in (X, csr_matrix(X)):
        ids = _feature_neighbours(matrix, "euclidean", lambda _: None)
        assert ids.shape == (len(X), 10)
        assert not np.any(ids == np.arange(len(X))[:, None])
        np.testing.assert_array_equal(X[ids, 0], np.repeat(X, 10, axis=1))


def test_refiner_keeps_earliest_best_and_does_not_change_inputs():
    rng = np.random.default_rng(123)
    X = rng.normal(size=(150, 8))
    xy = rng.normal(size=(150, 2)).astype(np.float32)
    orig = xy.copy()
    progress = []
    result = refine_recall(
        X, xy, steps=75, progress=lambda stage, value: progress.append((stage, value))
    )
    np.testing.assert_array_equal(xy, orig)
    assert result.coordinates.shape == xy.shape
    assert result.recall >= result.initial_recall
    assert result.checkpoint in (0, 25, 50, 75)
    assert [v for _, v in progress] == sorted(v for _, v in progress)
    assert progress[-1] == ("refining neighbour recall", 1)
    assert refine_recall(X[:11], xy[:11]) is None


def test_new_runs_default_on_and_tuning_or_explicit_opt_out_remain_off():
    assert main._fit_estimator_options({})["recall_refinement"] is True
    assert (
        main._fit_estimator_options({"recall_refinement": False})["recall_refinement"]
        is False
    )
    assert main._fit_estimator_options({}, tuning=True)["recall_refinement"] is False
    with pytest.raises(HTTPException):
        main._fit_estimator_options({"recall_refinement": "yes"})


def test_explorer_creates_and_refines_new_maps_without_changing_legacy_runs():
    with TemporaryDirectory() as tmp:
        store = Store(Path(tmp))
        X = np.random.default_rng(29).normal(size=(32, 5))
        dataset = store.create_dataset(
            "Rank review",
            "text",
            [{"id": str(i), "text": str(i)} for i in range(len(X))],
        )
        path = Path(tmp) / "features.npy"
        np.save(path, X)
        defaults = dict(
            n_msts=1, n_epochs=2, mst_method="prim", device="cpu", random_state=0
        )
        with (
            patch.object(main, "store", store),
            patch.object(main, "_validated_vectorizer", return_value={}),
        ):
            preprocess = store.create_preprocess(dataset["id"], {})
            store.update_preprocess(
                preprocess["id"], status="succeeded", feature_path=str(path)
            )
            legacy = store.create_run(
                dataset["id"],
                {"estimator": defaults, "preprocess_id": preprocess["id"]},
                "legacy",
            )
            main._run_fit(legacy["id"])
            legacy_job = store.run(legacy["id"])
            prior = Path(legacy_job["coordinate_path"]).read_bytes()
            with patch.object(store, "update_run", wraps=store.update_run) as updates:
                new = main.create_run(
                    dataset["id"],
                    BackgroundTasks(),
                    {"estimator": defaults, "preprocess_id": preprocess["id"]},
                )
                main._run_fit(new["id"])
                job = store.run(new["id"])
                assert job["status"] == "succeeded", job["error"]
                assert job["settings"]["estimator"]["recall_refinement"] is True
                result = job["settings"]["recall_refinement_result"]
                assert result["recall"] >= result["initial_recall"]
                assert any(
                    t.kwargs.get("stage") == "refining neighbour recall"
                    for t in updates.call_args_list
                )
                assert Path(legacy_job["coordinate_path"]).read_bytes() == prior
                assert (
                    "recall_refinement_result"
                    not in store.run(legacy["id"])["settings"]
                )
