"""Check that only reusable feature artifacts appear in the embedding chooser."""
import tempfile
import unittest
from pathlib import Path

from webapp.backend.app.store import Store


class SavedInputsTests(unittest.TestCase):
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
