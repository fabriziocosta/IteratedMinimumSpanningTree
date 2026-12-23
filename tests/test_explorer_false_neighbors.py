from fastapi.testclient import TestClient
import pytest
from fastapi import HTTPException

from webapp.backend.app.main import app, _fit_estimator_options


def test_api_exposes_defaults_and_zero_disables_penalty():
    fields = {item["name"]: item for item in TestClient(app).get("/api/estimator-parameters").json()}
    assert fields["coarse_false_neighbor_weight"]["default"] == .10
    assert fields["coarse_false_neighbor_radius_multiplier"]["default"] == 3.
    assert _fit_estimator_options({})["coarse_false_neighbor_weight"] == .10
    assert _fit_estimator_options({"coarse_false_neighbor_weight": 0})["coarse_false_neighbor_weight"] == 0
    assert _fit_estimator_options({"coarse_false_neighbor_radius_multiplier": None})[
        "coarse_false_neighbor_radius_multiplier"
    ] == 3.


@pytest.mark.parametrize("bad", [-1, True, float("inf"), "0.2"])
def test_api_rejects_invalid_loss_settings(bad):
    with pytest.raises(HTTPException, match="coarse_false_neighbor_weight"):
        _fit_estimator_options({"coarse_false_neighbor_weight": bad})
