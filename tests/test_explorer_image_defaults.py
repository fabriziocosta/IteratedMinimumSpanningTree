from fastapi.testclient import TestClient

from webapp.backend.app import main


def test_explorer_image_defaults_are_modality_specific_and_overridable():
    expected = dict(n_msts=2, n_levels=1, n_epochs=2000, learning_rate=.05, negative_ratio=5,
                    lambda_rep=.5, group_pca_init=True, coarse_landmark_layout=False,
                    point_false_neighbor_repair=False)
    client = TestClient(main.app)
    image = {p["name"]: p["default"] for p in client.get(
        "/api/estimator-parameters", params={"modality": "image"}
    ).json()}
    options = main._fit_estimator_options({}, "image")
    assert {k: image[k] for k in expected} == expected
    assert {k: options[k] for k in expected} == expected
    assert main._fit_estimator_options({"n_epochs": None}, "image")["n_epochs"] == 2000
    assert main._fit_estimator_options({"n_epochs": 73}, "image")["n_epochs"] == 73
    for modality in (None, "text", "graph", "tabular"):
        options = main._fit_estimator_options({}, modality)
        assert options["n_epochs"] == 2000 and options["coarse_landmark_layout"] is True


def test_fit_emphasis_profiles_validate_and_keep_existing_endpoint_defaults():
    client = TestClient(main.app)
    profiles = client.get("/api/fit-emphasis").json()
    assert [p["value"] for p in profiles] == [0, 25, 50, 75, 100]
    assert [p["estimator"]["n_epochs"] for p in profiles] == [30, 300, 900, 1500, 2000]
    for profile in profiles:
        assert set(profile["estimator"]) == set(profiles[0]["estimator"])
        assert not {"label_strength", "target_strength", "random_state"}.intersection(profile["estimator"])
        assert main._fit_estimator_options(profile["estimator"], "image") == {
            **main._fit_estimator_options({}, "image"), **profile["estimator"],
        }
    for modality, profile in [(None, profiles[0]), ("image", profiles[-1])]:
        defaults = main._fit_estimator_options({}, modality)
        if modality is None:
            assert defaults["n_epochs"] == 2000
            defaults["n_epochs"] = 30  # Selecting Hierarchy explicitly requests a short fit.
        assert {key: defaults[key] for key in profile["estimator"]} == profile["estimator"]
