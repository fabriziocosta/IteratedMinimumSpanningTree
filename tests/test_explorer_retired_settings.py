"""Saved maps keep their metadata; new fits omit retired settings."""
from webapp.backend.app import main


def test_retired_options_are_ignored_without_changing_saved_metadata():
    old = {"gravity_strength": .2, "mean_shift_iterations": 1,
           "recall_refinement": True, "recall_steps": 600, "stepwise_refinement": True,
           "intermediate_dimensions": 4, "n_msts": 23}
    assert main._without_retired_passes(old) == {"n_msts": 23}
    assert main._fit_estimator_options(old)["n_msts"] == 23
    assert old["gravity_strength"] == .2
    assert old["stepwise_refinement"] is True
    assert old["intermediate_dimensions"] == 4
    assert "stepwise_refinement" not in main._fit_estimator_options(old)
    params = {p["name"]: p["default"] for p in main.estimator_parameters()}
    assert not (set(old) - {"n_msts"}) & params.keys()
    assert params["use_mst_sampling"] is True
    assert params["mst_sampling_mode"] == "edges"
