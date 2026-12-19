"""Check that only reusable feature artifacts appear in the embedding chooser."""
import tempfile
import unittest
from pathlib import Path

from fastapi import HTTPException

from webapp.backend.app.store import Store
from webapp.backend.app import main


class SavedInputsTests(unittest.TestCase):
    def test_explorer_shares_layout_defaults_and_keeps_its_negative_ratio(self):
        defaults = {p["name"]: p["default"] for p in main.estimator_parameters()}
        expected = {"n_msts": 5, "n_epochs": 999, "label_strength": 0.0,
                    "density_compaction": True, "density_compaction_sparse_fraction": 0.99,
                    "density_compaction_neighbors": 10}
        options = main._fit_estimator_options({})
        for key, value in expected.items():
            self.assertEqual(defaults[key], value)
            self.assertEqual(options[key], value)
            self.assertEqual(main._estimator_signature.parameters[key].default, value)
        self.assertEqual(options["negative_ratio"], 2)
        self.assertEqual(main._estimator_signature.parameters["negative_ratio"].default, 5)

    def test_blank_numeric_fit_controls_use_displayed_defaults(self):
        options = main._fit_estimator_options({
            "n_epochs": None, "negative_ratio": 1,
            "gravity_strength": 0, "mean_shift_iterations": 0, "random_state": None,
        })
        self.assertEqual(options["n_epochs"], 999)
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
