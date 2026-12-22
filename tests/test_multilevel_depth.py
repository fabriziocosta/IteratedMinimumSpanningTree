import numpy as np
import pytest
from fastapi import BackgroundTasks, HTTPException
from sklearn.base import clone

from imste import IteratedMinimumSpanningTreeEmbedder, fit_graph_transform
from imste._multilevel import build_multilevel_hierarchy
from scipy.sparse import csr_matrix
from webapp.backend.app import main
from webapp.backend.app.store import Store


def test_explicit_depth_uses_graph_levels_not_a_guessed_size_threshold():
    path = np.column_stack((np.arange(511), np.arange(1, 512)))
    ranks = np.ones(len(path), dtype=int)
    def sizes(n_levels=None, base_size=64):
        return [int(labels.max()) + 1 for labels, _, _ in
                build_multilevel_hierarchy(512, path, ranks, reduction_ratio=4,
                                           base_size=base_size, n_levels=n_levels)]
    assert sizes() == [128, 32]
    assert sizes(0) == []
    assert sizes(1) == [128]
    assert sizes(3) == [128, 32, 8]
    assert sizes(99) == [128, 32, 8, 2]


def test_estimator_api_counts_levels_and_keeps_explicit_coordinates_precedence():
    X = np.random.default_rng(6).normal(size=(240, 3))
    estimator = IteratedMinimumSpanningTreeEmbedder(
        n_msts=1, n_epochs=0, multilevel_reduction_ratio=4, device="cpu",
        random_state=7, neighbor_repair=False, n_levels=2)
    assert clone(estimator).get_params()["n_levels"] == 2
    estimator.fit(X)
    assert estimator.multilevel_level_sizes_ == [60, 15]
    estimator.set_params(n_levels=None).fit(X)
    assert estimator.multilevel_level_sizes_ == []
    estimator.set_params(n_levels=1, multilevel_init=False).fit(X)
    assert estimator.multilevel_level_sizes_ == [60]
    estimator.set_params(n_levels=2, init_coordinates=X[:, :2]).fit(X)
    assert estimator.multilevel_level_sizes_ == []
    with pytest.raises(ValueError, match="n_levels"):
        estimator.set_params(n_levels=-1).fit(X)
    graph = csr_matrix(np.ones((12, 12)) - np.eye(12))
    assert fit_graph_transform(graph, n_levels=1, n_epochs=0).shape == (12, 2)


def test_explorer_posts_depth_and_records_actual_sizes(tmp_path, monkeypatch):
    store = Store(tmp_path)
    monkeypatch.setattr(main, "store", store)
    X = np.random.default_rng(6).normal(size=(128, 3))
    dataset = store.create_dataset("Depth", "text", [{"id": str(i), "text": str(i)} for i in range(len(X))])
    vectorizer = main._validated_vectorizer(dataset, {})
    prep = store.create_preprocess(dataset["id"], vectorizer)
    features = store.preprocess_dir(prep["id"]) / "features.npy"
    np.save(features, X)
    store.update_preprocess(prep["id"], status="succeeded", feature_path=str(features))
    parameters = {p["name"]: p for p in main.estimator_parameters()}
    assert parameters["n_levels"]["default"] == 3
    assert main._fit_estimator_options({})["n_levels"] == 3
    assert main._fit_estimator_options({"n_levels": None})["n_levels"] is None
    assert main._fit_estimator_options({"n_levels": 0})["n_levels"] == 0
    assert main._fit_estimator_options({"multilevel_init": False})["n_levels"] is None
    assert not main._LEGACY_MULTILEVEL_OPTIONS.intersection(parameters)
    assert main._fit_estimator_options({"multilevel_base_size": 16})["multilevel_base_size"] == 16
    for invalid in (-1, 1.5, "3", True):
        with pytest.raises(HTTPException) as error:
            main._fit_estimator_options({"n_levels": invalid})
        assert error.value.status_code == 400
    run = main.create_run(dataset["id"], BackgroundTasks(), {
        "vectorizer": vectorizer, "preprocess_id": prep["id"],
        "estimator": {"n_levels": 2, "n_msts": 1, "n_epochs": 0, "neighbor_repair": False},
    })
    main._run_fit(run["id"])
    saved = store.run(run["id"])
    assert saved["status"] == "succeeded", saved["error"]
    assert saved["settings"]["estimator"]["n_levels"] == 2
    assert saved["settings"]["multilevel_level_sizes"] == [4]
