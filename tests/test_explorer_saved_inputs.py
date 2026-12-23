"""Check that only reusable feature artifacts appear in the embedding chooser."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
from fastapi import HTTPException

from webapp.backend.app.store import Store
from webapp.backend.app import main


class SavedInputsTests(unittest.TestCase):
    def test_explorer_displays_and_applies_its_fit_defaults(self):
        defaults = {p["name"]: p["default"] for p in main.estimator_parameters()}
        expected = {"n_msts": 5, "n_epochs": 2000, "n_levels": 1, "label_strength": 0.0, "group_pca_init": True}
        options = main._fit_estimator_options({})
        for key, value in expected.items():
            self.assertEqual(defaults[key], value)
            self.assertEqual(options[key], value)
        self.assertEqual(options["negative_ratio"], 2)
        self.assertEqual(main._estimator_signature.parameters["negative_ratio"].default, 2)

    def test_explorer_default_payload_fits_with_group_placement(self):
        payload = {p["name"]: p["default"] for p in main.estimator_parameters()}
        options = main._fit_estimator_options(payload)
        self.assertTrue(options.pop("local_refinement"))
        model = main.IteratedMinimumSpanningTreeEmbedder(**options)
        self.assertTrue(model.coarse_landmark_layout)
        self.assertTrue(model.point_false_neighbor_repair)
        data = np.random.default_rng(4).normal(size=(256, 5))
        layout = model.fit_transform(data)
        self.assertEqual(len(model.multilevel_level_sizes_), 1)
        self.assertEqual(layout.shape, (256, 2))
        self.assertTrue(np.isfinite(layout).all())
        self.assertGreater(np.ptp(layout), 0)
        self.assertGreater(model.landmark_local_charts_, 0)
        self.assertIsNotNone(model.point_false_neighbor_repair_)

    def test_blank_numeric_fit_controls_use_displayed_defaults(self):
        options = main._fit_estimator_options({
            "n_epochs": None, "negative_ratio": 1,
            "gravity_strength": 0, "mean_shift_iterations": 0, "random_state": None,
        })
        self.assertEqual(options["n_epochs"], 2000)
        self.assertEqual(options["negative_ratio"], 1)
        self.assertNotIn("gravity_strength", options)
        self.assertNotIn("mean_shift_iterations", options)
        self.assertIsNone(options["random_state"])
        self.assertEqual(main._fit_estimator_options({"n_epochs": 0})["n_epochs"], 0)
        for value in (-1, 2.5, "50", True):
            with self.subTest(value=value), self.assertRaises(HTTPException) as error:
                main._fit_estimator_options({"n_epochs": value})
            self.assertEqual(error.exception.status_code, 400)

    def test_scope_status_and_artifact_availability(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            store = Store(path)
            first = store.create_dataset("A", "text", [{"id": "a", "text": "one"}])
            second = store.create_dataset("B", "text", [{"id": "b", "text": "two"}])
            good = store.create_preprocess(first["id"], {"model_name": "fixture"})
            no_file = store.create_preprocess(first["id"], {})
            failed = store.create_preprocess(first["id"], {})
            other = store.create_preprocess(second["id"], {})
            store.create_preprocess(first["id"], {})  # queued
            artifact = path / "fixture.npy"
            artifact.touch()
            store.update_preprocess(good["id"], status="succeeded", feature_path=str(artifact))
            store.update_preprocess(no_file["id"], status="succeeded", feature_path=str(path / "missing"))
            store.update_preprocess(failed["id"], status="failed", feature_path=str(artifact))
            store.update_preprocess(other["id"], status="succeeded", feature_path=str(artifact))

            records = store.saved_preprocesses(first["id"])
            self.assertEqual([record["id"] for record in records], [good["id"]])
            self.assertEqual(records[0]["settings"], {"model_name": "fixture"})
            self.assertNotIn("feature_path", records[0])
            self.assertEqual([record["id"] for record in store.saved_preprocesses(second["id"])], [other["id"]])


if __name__ == "__main__":
    unittest.main()
