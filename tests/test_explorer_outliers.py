"""The Explorer ranks only visible points, using notebook LOF and original coordinates."""
from unittest.mock import patch

import numpy as np
import pytest
from fastapi import HTTPException
from imste._outliers import _score_embedding

from webapp.backend.app import main
from webapp.backend.app.store import Store


def test_viewport_outliers_match_notebook_and_filters(tmp_path):
    store = Store(tmp_path)
    rng = np.random.default_rng(42)
    xy = np.vstack([rng.normal(0, 0.1, (32, 2)), [[2, 2], [3, 3], [20, 20]]])
    items = [{"id": str(i), "vector": point.tolist(), "metadata": {"label": "hidden" if i == 33 else "shown"}}
             for i, point in enumerate(xy)]
    ds = store.create_dataset("Outliers", "tabular", items)
    run = store.create_run(ds["id"], {"estimator": {}}, "Source")
    cp = store.run_dir(run["id"]) / "coordinates.npy"
    np.save(cp, xy)
    store.update_run(run["id"], status="succeeded", coordinate_path=str(cp))
    body = {"bounds": {"xmin": -1, "xmax": 5, "ymin": -1, "ymax": 5},
            "color_column": "label", "hidden_categories": ["hidden"], "k": 15, "count": 12}
    with patch.object(main, "store", store):
        result = main.viewport_outliers(run["id"], body)
        assert result["visible_count"] == 33
        assert result["k"] == 15
        assert result["outliers"][0]["id"] == "32"
        scores, mutual, ranked, _ = _score_embedding(xy[:33], 15)
        assert [p["id"] for p in result["outliers"]] == [str(i) for i in ranked[:12]]
        for p in result["outliers"]:
            i = int(p["id"])
            assert (p["x"], p["y"]) == tuple(xy[i])
            assert p["lof"] == pytest.approx(scores[i])
            assert p["mutual_neighbors"] == mutual[i]
        tiny = main.viewport_outliers(run["id"], {**body, "bounds": {"xmin": 1, "xmax": 4, "ymin": 1, "ymax": 4}})
        assert tiny["visible_count"] == 1
        assert tiny["outliers"] == []
        empty = main.viewport_outliers(run["id"], {**body, "bounds": {"xmin": 5, "xmax": 6, "ymin": 5, "ymax": 6}})
        assert empty["visible_count"] == 0 and not empty["outliers"]
        with pytest.raises(HTTPException):
            main.viewport_outliers(run["id"], {**body, "k": 0})
        subset = [5, 9, 17, 32]
        child = store.create_run(ds["id"], {"viewport_refit": {"rows": subset}}, "Local")
        child_cp = store.run_dir(child["id"]) / "coordinates.npy"
        np.save(child_cp, xy[subset])
        store.update_run(child["id"], status="succeeded", coordinate_path=str(child_cp))
        local = main.viewport_outliers(child["id"], {**body, "k": 2})
        assert local["visible_count"] == 4
        assert {p["id"] for p in local["outliers"]} == set(map(str, subset))
        for p in local["outliers"]:
            assert p["id"] == str(subset[p["row"]])
        np.testing.assert_array_equal(np.load(cp), xy)
