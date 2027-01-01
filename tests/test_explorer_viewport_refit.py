"""A viewport refit derives a separate map from the same dataset and subset features."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from fastapi import BackgroundTasks, HTTPException

from webapp.backend.app import main
from webapp.backend.app.store import Store


class ViewportRefitTests(unittest.TestCase):
    def test_uses_source_feature_rows_and_keeps_id_alignment(self):
        with tempfile.TemporaryDirectory() as tmp:
            s = Store(Path(tmp))
            dataset = s.create_dataset("Text", "text", [
                {"id": str(i), "text": "word " * i, "metadata": {"label": "hide" if i == 2 else "show"}}
                for i in range(8)
            ])
            source = s.create_run(dataset["id"], {"estimator": {"n_msts": 3, "init_coordinates": [[1, 2]] * 8}}, "Full")
            directory = s.run_dir(source["id"])
            coords = np.column_stack((np.arange(8.), np.zeros(8)))
            features = np.arange(40.).reshape(8, 5)
            cp, fp = directory / "coordinates.npy", directory / "features.npy"
            np.save(cp, coords)
            np.save(fp, features)
            s.update_run(source["id"], coordinate_path=str(cp), feature_path=str(fp), status="succeeded")
            bounds = {"xmin": 1., "xmax": 4., "ymin": -1., "ymax": 1.}
            tasks = BackgroundTasks()
            with patch.object(main, "store", s):
                refit = main.refit_viewport(source["id"], {
                    "bounds": bounds, "color_column": "label", "hidden_categories": ["hide"],
                }, tasks)
                self.assertEqual(refit["settings"]["viewport_refit"]["rows"], [1, 3, 4])
                self.assertEqual(refit["settings"]["estimator"]["n_msts"], 1)
                self.assertIsNone(refit["settings"]["estimator"]["init_coordinates"])
                self.assertNotEqual(refit["id"], source["id"])
                with patch.object(main, "IteratedMinimumSpanningTreeEmbedder") as estimator:
                    estimator.return_value.fit_transform.return_value = np.array([[0., 1.], [0., 0.], [1., 0.]])
                    main._run_fit(refit["id"])
                    np.testing.assert_array_equal(estimator.return_value.fit_transform.call_args.args[0], features[[1, 3, 4]])
                points = main.view_points(refit["id"], limit=100)["points"]
                self.assertEqual([p["id"] for p in points], ["1", "3", "4"])
                self.assertEqual(main.pick_point(refit["id"], 0., 0.)["id"], "3")
                near = main.neighbors(refit["id"], "3", count=30)
                self.assertEqual({p["id"] for p in near["neighbors"]}, {"1", "4"})
                self.assertEqual(near["center"]["word_count"], 3)
                self.assertEqual(main.view_points(source["id"], limit=100)["visible_count"], 8)
                np.testing.assert_array_equal(np.load(cp), coords)

                # A first-level map saved in v1.0.34 has no lineage fields.
                legacy = s.run(refit["id"])["settings"]
                for key in ("source_rows", "depth", "root_run_id", "root_bounds"):
                    legacy["viewport_refit"].pop(key)
                s.update_run_settings(refit["id"], legacy)

                narrow = {"xmin": -.1, "xmax": 1.1, "ymin": -.1, "ymax": .1}
                parent = refit["id"]
                for depth in (2, 3, 4):
                    nested = main.refit_viewport(parent, {
                        "bounds": narrow, "color_column": "label", "hidden_categories": ["hide"],
                    }, BackgroundTasks())
                    lineage = nested["settings"]["viewport_refit"]
                    self.assertEqual(lineage["source_run_id"], parent)
                    self.assertEqual(lineage["root_run_id"], source["id"])
                    self.assertEqual(lineage["root_bounds"], bounds)
                    self.assertEqual(lineage["rows"], [3, 4])
                    self.assertEqual(lineage["source_rows"], [1, 2] if depth == 2 else [0, 1])
                    self.assertEqual(lineage["depth"], depth)
                    with patch.object(main, "IteratedMinimumSpanningTreeEmbedder") as estimator:
                        estimator.return_value.fit_transform.return_value = np.array([[0., 0.], [1., 0.]])
                        main._run_fit(nested["id"])
                        np.testing.assert_array_equal(estimator.return_value.fit_transform.call_args.args[0], features[[3, 4]])
                    self.assertEqual([p["id"] for p in main.view_points(nested["id"], limit=100)["points"]], ["3", "4"])
                    parent = nested["id"]
                np.testing.assert_array_equal(np.load(cp), coords)

    def test_no_cap_and_empty_or_invalid_viewports_are_reported(self):
        xy = np.zeros((4500, 2))
        _, rows = main._viewport_refit_rows({}, {"bounds": {"xmin": -1, "xmax": 1, "ymin": -1, "ymax": 1}}, xy)
        self.assertEqual(rows, list(range(4500)))
        with self.assertRaisesRegex(HTTPException, "no visible points"):
            main._viewport_refit_rows({}, {"bounds": {"xmin": 3, "xmax": 4, "ymin": 3, "ymax": 4}}, xy)
        with self.assertRaisesRegex(HTTPException, "positive width"):
            main._viewport_refit_rows({}, {"bounds": {"xmin": 1, "xmax": 0, "ymin": 0, "ymax": 1}}, xy)

    def test_single_point_opens_without_fitting(self):
        with tempfile.TemporaryDirectory() as tmp:
            s = Store(Path(tmp))
            dataset = s.create_dataset("Text", "text", [{"id": "a", "text": "alpha"}, {"id": "b", "text": "beta"}])
            source = s.create_run(dataset["id"], {"estimator": {"n_msts": 3}}, "Full")
            folder = s.run_dir(source["id"])
            features, coords = folder / "features.npy", folder / "coordinates.npy"
            np.save(features, np.array([[1., 2.], [3., 4.]]))
            np.save(coords, np.array([[0., 0.], [1., 1.]]))
            s.update_run(source["id"], status="succeeded", coordinate_path=str(coords), feature_path=str(features))
            with patch.object(main, "store", s):
                child = main.refit_viewport(source["id"], {
                    "bounds": {"xmin": .5, "xmax": 1.5, "ymin": .5, "ymax": 1.5},
                }, BackgroundTasks())
                with patch.object(main, "IteratedMinimumSpanningTreeEmbedder", side_effect=AssertionError("Unexpected fit")):
                    main._run_fit(child["id"])
                result = s.run(child["id"])
                self.assertEqual(result["stage"], "single point")
                points = main.view_points(child["id"], limit=100)["points"]
                self.assertEqual([p["id"] for p in points], ["b"])
                self.assertEqual(main.neighbors(child["id"], "b", count=10)["neighbors"], [])


if __name__ == "__main__":
    unittest.main()


def test_similarity_alignment_keeps_geometry_and_matches_source():
    from webapp.backend.app.viewport_alignment import align_viewport_coordinates
    from scipy.spatial.distance import pdist
    z = np.array([[0., 1.], [0., 0.], [2., 0.], [3., 4.]])
    target = 2.5 * z[:, ::-1] + [12, -6]
    aligned = align_viewport_coordinates(z, target)
    np.testing.assert_allclose(aligned,target,atol=1e-10)
    np.testing.assert_allclose(pdist(aligned),2.5*pdist(z))
    np.testing.assert_array_equal(z,np.array([[0.,1.],[0.,0.],[2.,0.],[3.,4.]]))


def test_align_requested_local_map_preserves_source_and_nearest_neighbors(tmp_path):
    from webapp.backend.app.viewport_alignment import align_viewport_coordinates
    s = Store(tmp_path)
    dataset = s.create_dataset("Aligned", "tabular", [{"id": str(i),"vector":[float(i),float(i*i)]} for i in range(4)])
    source = s.create_run(dataset["id"], {"estimator":{"n_epochs":4,"local_refinement":False}}, "Source")
    folder = s.run_dir(source["id"])
    z=np.array([[0.,1.],[0.,0.],[2.,0.],[3.,4.]])
    target=2.5*z[:,::-1]+[12,-6]
    cp,fp=folder/"coordinates.npy",folder/"features.npy"
    np.save(cp,target);np.save(fp,z)
    s.update_run(source["id"],coordinate_path=str(cp),feature_path=str(fp),status="succeeded")
    with patch.object(main,"store",s):
        refit=main.refit_viewport(source["id"],{"bounds":{"xmin":0.,"xmax":30.,"ymin":-20.,"ymax":20.},"align_to_source":True},BackgroundTasks())
        with patch.object(main,"IteratedMinimumSpanningTreeEmbedder") as estimator:
            estimator.return_value.fit_transform.return_value=z
            main._run_fit(refit["id"])
        result=s.run(refit["id"])
        assert result["status"]=="succeeded",result["error"]
        np.testing.assert_allclose(np.load(result["coordinate_path"]),target,atol=1e-5)
        np.testing.assert_array_equal(np.load(cp),target)
        assert main.pick_point(refit["id"],*target[2])["id"]=="2"


def test_completed_refit_reused_for_same_rows_but_not_changed_selection(tmp_path):
    s = Store(tmp_path)
    ds = s.create_dataset("Cache", "tabular", [{"id": str(i), "vector": [float(i), 1.]} for i in range(5)])
    source = s.create_run(ds["id"], {"estimator": {"n_epochs": 4}}, "Source")
    xy = np.column_stack([np.arange(5.), np.zeros(5)])
    cp, fp = s.run_dir(source["id"]) / "coordinates.npy", s.run_dir(source["id"]) / "features.npy"
    np.save(cp, xy); np.save(fp, xy)
    s.update_run(source["id"], status="succeeded", coordinate_path=str(cp), feature_path=str(fp))
    bounds = {"xmin": -.1, "xmax": 2.1, "ymin": -1., "ymax": 1.}
    with patch.object(main, "store", s):
        initial = main.refit_viewport(source["id"], {"bounds": bounds, "align_to_source": True}, BackgroundTasks())
        with patch.object(main, "IteratedMinimumSpanningTreeEmbedder") as estimator:
            estimator.return_value.fit_transform.return_value = xy[:3]
            main._run_fit(initial["id"])
        assert s.run(initial["id"])["status"] == "succeeded"
        tasks = BackgroundTasks()
        reopened = main.refit_viewport(source["id"], {"bounds": {**bounds, "xmax": 2.5}, "align_to_source": True}, tasks)
        assert reopened["id"] == initial["id"]
        assert reopened["status"] == "succeeded"
        assert not tasks.tasks
        other = main.refit_viewport(source["id"], {"bounds": {**bounds, "xmax": 3.5}, "align_to_source": True}, BackgroundTasks())
        assert other["id"] != initial["id"]
        unaligned = main.refit_viewport(source["id"], {"bounds": bounds}, BackgroundTasks())
        assert unaligned["id"] != initial["id"]
