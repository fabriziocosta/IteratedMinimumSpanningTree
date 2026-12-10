"""Exercise stepwise IMSTE through the estimator and Explorer's run path."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.sparse import csr_matrix, eye
from sklearn.base import clone
from fastapi import HTTPException

from imste import IteratedMinimumSpanningTreeEmbedder
from webapp.backend.app import main
from webapp.backend.app.store import Store


OPTIONS = dict(n_msts=1, n_epochs=2, metric="euclidean", mst_method="prim",
               gravity_strength=0, mean_shift_iterations=0, device="cpu", random_state=27)


class StepwiseTests(unittest.TestCase):
    def test_matches_two_explicit_fits_and_preserves_input_contract(self):
        X = csr_matrix(np.random.default_rng(9).normal(size=(20, 8)))
        dimensions = 5
        first = IteratedMinimumSpanningTreeEmbedder(**OPTIONS, n_components=dimensions).fit_transform(X)
        direct = IteratedMinimumSpanningTreeEmbedder(**OPTIONS).fit_transform(first)
        estimator = clone(IteratedMinimumSpanningTreeEmbedder(
            **OPTIONS, stepwise_refinement=True, intermediate_dimensions=dimensions
        ))
        np.testing.assert_array_equal(estimator.fit_transform(X), direct)
        np.testing.assert_array_equal(estimator.stepwise_embedding_, first)
        np.testing.assert_array_equal(estimator.transform(X), direct)
        self.assertEqual(estimator.n_features_in_, 8)
        self.assertGreater(estimator.stepwise_intermediate_time_, 0)
        self.assertGreaterEqual(estimator.fit_time_, estimator.stepwise_intermediate_time_)
        with self.assertRaisesRegex(ValueError, "original training rows"):
            estimator.transform(X[::-1])
        estimator.set_params(stepwise_refinement=False).fit(X)
        self.assertFalse(hasattr(estimator, "stepwise_embedding_"))
        self.assertEqual(estimator.stepwise_intermediate_time_, 0)

    def test_intermediate_has_no_2d_refinement_and_final_honors_initial_coordinates(self):
        X = np.random.default_rng(8).normal(size=(20, 8))
        init = np.random.default_rng(7).normal(size=(20, 2))
        options = {**OPTIONS, "n_epochs": 0}
        first = IteratedMinimumSpanningTreeEmbedder(**options, n_components=4).fit_transform(X)
        estimator = IteratedMinimumSpanningTreeEmbedder(
            **{**options, "gravity_strength": 0.2, "mean_shift_iterations": 2},
            stepwise_refinement=True, init_coordinates=init,
        ).fit(X)
        np.testing.assert_array_equal(estimator.stepwise_embedding_, first)
        np.testing.assert_allclose(estimator.embedding_before_gravity_, init, atol=1e-7)
        self.assertGreater(estimator.mean_shift_iterations_, 0)

    def test_validates_options_without_changing_ordinary_fits(self):
        X = np.ones((4, 3))
        for bad in (2, 0, True, 3.5, "4"):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(ValueError, "intermediate_dimensions"):
                    IteratedMinimumSpanningTreeEmbedder(**OPTIONS, stepwise_refinement=True, intermediate_dimensions=bad).fit(X)
                with self.assertRaises(HTTPException) as error:
                    main._fit_estimator_options({"stepwise_refinement": True, "intermediate_dimensions": bad})
                self.assertEqual(error.exception.status_code, 400)
        with self.assertRaisesRegex(ValueError, "feature-based"):
            IteratedMinimumSpanningTreeEmbedder(**OPTIONS, stepwise_refinement=True).fit_graph(eye(4))

    def test_run_reports_both_passes_and_retains_original_features(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = Store(Path(tmp))
            X = np.random.default_rng(5).normal(size=(20, 9))
            dataset = store.create_dataset("Stepwise test", "text", [{"id": str(i), "text": str(i)} for i in range(len(X))])
            preprocess = store.create_preprocess(dataset["id"], {})
            path = Path(tmp) / "original.npy"
            np.save(path, X)
            store.update_preprocess(preprocess["id"], status="succeeded", feature_path=str(path))
            run = store.create_run(dataset["id"], {
                "estimator": {**OPTIONS, "stepwise_refinement": True, "intermediate_dimensions": 4},
                "preprocess_id": preprocess["id"],
            }, "Test")
            with patch.object(main, "store", store), patch.object(store, "update_run", wraps=store.update_run) as updates:
                main._run_fit(run["id"])
            job = store.run(run["id"])
            self.assertEqual(job["status"], "succeeded", job["error"])
            self.assertEqual(job["feature_path"], str(path))
            self.assertEqual(np.load(job["coordinate_path"]).shape, (20, 2))
            progress = [entry.kwargs for entry in updates.call_args_list]
            for stage in ("Pass 1 of 2 · 4D", "Pass 2 of 2 · 2D"):
                self.assertTrue(any(entry.get("stage", "").startswith(stage) for entry in progress))
            fractions = [entry["progress"] for entry in progress]
            self.assertEqual(fractions, sorted(fractions))
