"""Map sizing reads original document/image/graph data, including saved data."""
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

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

    def test_original_image_area_and_graph_size_are_cached_and_sent_to_map(self):
        with tempfile.TemporaryDirectory() as tmp:
            s = Store(Path(tmp))
            images = []
            for name, width, height in (("portrait", 20, 30), ("large", 80, 100)):
                buf = io.BytesIO()
                Image.new("RGB", (width, height)).save(buf, "PNG")
                images.append({"id": name, "asset_path": name + ".png", "asset_bytes": buf.getvalue().hex()})
            image = s.create_dataset("Images", "image", images)
            graphs = s.create_dataset("Graphs", "graph", [
                {"id": "small", "graph": {"nodes": ["a", "b"], "edges": [{"source": "a", "target": "b"}]}},
                {"id": "empty", "graph": {"nodes": [], "edges": []}},
            ])
            for dataset, expected in ((image, [600, 8000]), (graphs, [3, 0])):
                run = s.create_run(dataset["id"], {}, "Map")
                path = s.run_dir(run["id"]) / "coordinates.npy"
                np.save(path, np.array([[0.0, 0.0], [1.0, 0.0]]))
                s.update_run(run["id"], status="succeeded", coordinate_path=str(path))
                with patch.object(main, "store", s):
                    points = main.view_points(run["id"], limit=100)["points"]
                    local = main.neighbors(run["id"], points[0]["id"], count=1)
                self.assertEqual([point["item_size"] for point in points], expected)
                self.assertEqual(local["center"]["item_size"], expected[0])
                self.assertEqual(local["neighbors"][0]["item_size"], expected[1])
                reopened = Store(Path(tmp))
                with patch.object(reopened, "_visual_size", side_effect=AssertionError("Read a cached asset")):
                    self.assertEqual(reopened.visual_sizes(dataset["id"], dataset["modality"]), expected)
            s.delete_dataset(image["id"])
            self.assertEqual(s.visual_sizes(image["id"], "image"), [])


if __name__ == "__main__":
    unittest.main()
