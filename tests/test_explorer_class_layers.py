"""Categorical map layers show rarer classes above the largest class."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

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

    def test_plotly_points_keep_all_categories_at_overlaps(self):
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

            with patch.object(main, "store", s):
                view = main.view_points(run["id"], xmin=-.1, xmax=.1, ymin=-.1, ymax=.1, limit=100)
                self.assertEqual(view["visible_count"], 3)
                self.assertEqual([point["metadata"]["label"] for point in view["points"]],
                                 ["a-minority", "z-majority", "z-majority"])
