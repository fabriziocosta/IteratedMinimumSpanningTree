"""Only text-map payloads include document word counts, including saved data."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from webapp.backend.app import main
from webapp.backend.app.store import Store


class DocumentSizeTests(unittest.TestCase):
    def test_counts_from_new_and_reopened_text_datasets(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = Store(Path(tmp))
            d = store.create_dataset("Text", "text", [
                {"id": "short", "text": "one\ttwo\nthree", "metadata": {"word_count": "original metadata"}},
                {"id": "long", "text": "word " * 200},
                {"id": "empty", "text": " \t"},
            ])
            graph = store.create_dataset("Graphs", "graph", [{"id": "g", "text": "graph annotation"}])
            self.assertEqual([i["word_count"] for i in store.summaries(d["id"])], [3, 200, 0])
            run = store.create_run(d["id"], {}, "Saved text map")
            path = store.run_dir(run["id"]) / "coordinates.npy"
            np.save(path, np.array([[0., 0.], [1., 0.], [2., 1.]]))
            store.update_run(run["id"], status="succeeded", coordinate_path=str(path))
            reopened = Store(Path(tmp))
            self.assertNotIn("word_count", reopened.summaries(graph["id"])[0])
            with patch.object(main, "store", reopened):
                points = main.view_points(run["id"], limit=100)["points"]
                local = main.neighbors(run["id"], "long", count=2)
            self.assertEqual([p["word_count"] for p in points], [3, 200, 0])
            self.assertEqual(points[0]["metadata"], {"word_count": "original metadata"})
            self.assertEqual(local["center"]["word_count"], 200)
            self.assertEqual({p["id"]: p["word_count"] for p in local["neighbors"]}, {"short": 3, "empty": 0})


if __name__ == "__main__":
    unittest.main()
