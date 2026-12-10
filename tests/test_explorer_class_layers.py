"""Categorical map layers show rarer classes above the largest class."""
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from webapp.backend.app import main
from webapp.backend.app.store import Store


class ClassLayersTests(unittest.TestCase):
    def test_dominant_class_is_based_on_full_dataset_and_ties_keep_normal_order(self):
        with tempfile.TemporaryDirectory() as directory:
            s = Store(Path(directory))
            items = [{"id": str(i), "text": "Fixture", "metadata": {
                "label": label, "tied": str(i % 2)
            }} for i, label in enumerate(("minor", "major", "major", "major"))]
            dataset = s.create_dataset("Classes", "text", items)
            with patch.object(main, "store", s):
                classes = main.dataset_categories(dataset["id"], "label")
                self.assertEqual(classes["categories"], ["major", "minor"])
                self.assertEqual(classes["largest_class"], "major")
                self.assertIsNone(main.dataset_categories(dataset["id"], "tied")["largest_class"])

    def test_raster_overlays_rare_class_and_preserves_filter_and_colors(self):
        try:
            import datashader  # noqa: F401
        except ImportError:
            self.skipTest("Datashader is not installed")
        with tempfile.TemporaryDirectory() as directory:
            s = Store(Path(directory))
            points = [(-.8, 0, "a-minority"), (0, 0, "a-minority"),
                      (0, 0, "z-majority"), (0, 0, "z-majority"), (.8, 0, "z-majority")]
            dataset = s.create_dataset("Classes", "text", [
                {"id": str(i), "text": "Fixture", "metadata": {"label": label}}
                for i, (_, _, label) in enumerate(points)
            ])
            run = s.create_run(dataset["id"], {}, "Overlapping")
            path = s.run_dir(run["id"]) / "coordinates.npy"
            np.save(path, np.asarray([point[:2] for point in points]))
            s.update_run(run["id"], status="succeeded", coordinate_path=str(path))

            def render(hidden=None):
                result = main.raster(run["id"], -1, 1, -1, 1, width=101, height=101,
                                     color_column="label", hidden_categories=hidden)
                with Image.open(io.BytesIO(result.body)) as output:
                    return output.getpixel((50, 50))

            with patch.object(main, "store", s):
                self.assertEqual(render(), (82, 111, 221))  # minority color at overlap
                self.assertEqual(render('["a-minority"]'), (232, 121, 103))
                self.assertEqual(render('["z-majority"]'), (82, 111, 221))
                self.assertEqual(render('["a-minority","z-majority"]'), (255, 255, 255))
