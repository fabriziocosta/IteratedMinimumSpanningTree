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

    def test_rejects_empty_or_oversized_viewports_and_bad_ranges(self):
        xy = np.zeros((main.VIEWPORT_REFIT_LIMIT + 1, 2))
        with self.assertRaisesRegex(HTTPException, "Select between"):
            main._viewport_refit_rows({}, {"bounds": {"xmin": -1, "xmax": 1, "ymin": -1, "ymax": 1}}, xy)
        with self.assertRaisesRegex(HTTPException, "0 points"):
            main._viewport_refit_rows({}, {"bounds": {"xmin": 3, "xmax": 4, "ymin": 3, "ymax": 4}}, xy)
        with self.assertRaisesRegex(HTTPException, "positive width"):
            main._viewport_refit_rows({}, {"bounds": {"xmin": 1, "xmax": 0, "ymin": 0, "ymax": 1}}, xy)


if __name__ == "__main__":
    unittest.main()
