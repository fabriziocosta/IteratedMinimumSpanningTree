"""Image input generation supports cached centered PCA and raw features."""
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from fastapi import BackgroundTasks, HTTPException
from PIL import Image
from sklearn.decomposition import PCA

from webapp.backend.app import main
from webapp.backend.app.store import Store


def image_items(count=60):
    rng = np.random.default_rng(12)
    for index in range(count):
        data = io.BytesIO()
        Image.fromarray(rng.integers(0, 256, size=(28, 28), dtype=np.uint8)).save(data, "PNG")
        yield {"id": str(index), "asset_path": f"{index}.png", "asset_bytes": data.getvalue().hex()}


class ImagePcaTests(unittest.TestCase):
    def test_new_jobs_default_to_raw_and_cache_separately_from_pca(self):
        with tempfile.TemporaryDirectory() as workspace:
            store = Store(Path(workspace))
            dataset_id = store.create_dataset("Images", "image", list(image_items()))["id"]
            opts = {"method": "none", "pixel_size": 28, "pixel_color": "grayscale"}
            with patch.object(main, "store", store):
                legacy = store.create_preprocess(dataset_id, opts)
                main._run_preprocess(legacy["id"])
                self.assertEqual(np.load(store.preprocess(legacy["id"])["feature_path"]).shape, (60, 784))

                def generate(settings):
                    tasks = BackgroundTasks()
                    operation = main.start_preprocess(dataset_id, tasks, {"vectorizer": settings})
                    if tasks.tasks:
                        main._run_preprocess(operation["id"])
                    operation = store.preprocess(operation["id"])
                    self.assertEqual(operation["status"], "succeeded", operation["error"])
                    return operation, np.load(operation["feature_path"])

                default, raw_default = generate(opts)
                self.assertEqual(default["settings"]["pca_dimensions"], 0)
                self.assertEqual(raw_default.shape, (60, 784))
                np.testing.assert_array_equal(raw_default, np.load(store.preprocess(legacy["id"])["feature_path"]))
                reduced50, scores = generate({**opts, "pca_dimensions": 50})
                self.assertEqual(scores.shape, (60, 50))
                np.testing.assert_allclose(scores.mean(axis=0), 0, atol=1e-5)
                self.assertEqual(scores.dtype, np.float32)
                self.assertEqual(generate({**opts, "pca_dimensions": 50})[0]["id"], reduced50["id"])
                custom, reduced = generate({**opts, "pca_dimensions": 12})
                self.assertEqual(reduced.shape, (60, 12))
                raw, features = generate({**opts, "pca_dimensions": 0})
                self.assertEqual(features.shape, (60, 784))
                self.assertEqual(raw["id"], default["id"])
                self.assertEqual(len({legacy["id"], default["id"], custom["id"], reduced50["id"]}), 4)
                self.assertEqual(store.preprocess(legacy["id"])["settings"], opts)
                for bad in (-1, True, 1.5, "50"):
                    with self.subTest(bad=bad), self.assertRaises(HTTPException) as error:
                        main.start_preprocess(dataset_id, BackgroundTasks(), {"vectorizer": {**opts, "pca_dimensions": bad}})
                    self.assertEqual(error.exception.status_code, 400)

    def test_pca_can_return_more_than_512_image_dimensions(self):
        dataset = {"modality": "image"}
        settings = main._validated_vectorizer(
            dataset, {"method": "none", "pca_dimensions": 1024}
        )
        pixels = np.eye(514, 513, dtype=np.float32)
        with patch.object(main, "_raw_inputs", return_value=list(range(514))), patch.object(
            main, "_raw_image_pixels", return_value=pixels
        ):
            features = main._vectorize_dataset(dataset, [], settings, lambda _: None)
        self.assertEqual(features.shape, (514, 513))

    def test_image_model_features_are_centered_and_small_input_is_capped(self):
        features = np.array([[1., 1., 3., 5.], [2., 3., 1., 7.], [3., 1., 2., 2.]], dtype=np.float32)
        with patch.object(main, "_raw_inputs", return_value=["one", "two", "three"]), patch.object(main, "make_preprocessor") as make:
            make.return_value.transform.return_value = features.copy()
            result = main._vectorize_dataset({"modality": "image"}, [], {
                "method": "embeddinggemma", "pca_dimensions": 50,
            }, lambda _: None)
            self.assertNotIn("pca_dimensions", make.call_args.kwargs["options"])
        self.assertEqual(result.shape, (3, 2))
        expected = PCA(n_components=2).fit_transform(features)
        np.testing.assert_allclose(result @ result.T, expected @ expected.T, rtol=1e-5)
