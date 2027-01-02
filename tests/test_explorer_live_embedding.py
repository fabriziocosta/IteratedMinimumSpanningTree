"""The Explorer's live snapshots are transient and do not change fitting."""
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from imste import IteratedMinimumSpanningTreeEmbedder
from webapp.backend.app.live_embedding import LiveEmbeddings, preview_epochs
from webapp.backend.app import main
from webapp.backend.app.store import Store


class LiveEmbeddingTests(unittest.TestCase):
    def test_exact_checkpoint_cadence_and_independent_optimizer_copy(self):
        self.assertEqual(preview_epochs(19), ())
        self.assertEqual(preview_epochs(20), (20,))
        self.assertEqual(preview_epochs(401), (20, 200, 400))
        x = np.random.default_rng(7).normal(size=(12, 4))
        options = dict(n_msts=1, n_epochs=401, n_levels=0, mst_method="prim", device="cpu",
                       negative_ratio=1, random_state=42)
        baseline = IteratedMinimumSpanningTreeEmbedder(**options).fit_transform(x)
        frames = []

        def observe(coordinates, epoch, total):
            self.assertEqual(coordinates.shape, (12, 2))
            self.assertEqual(total, 401)
            frames.append((epoch, coordinates.copy()))
            # Observer corruption must never influence the optimizer.
            coordinates[:] = 0

        result = IteratedMinimumSpanningTreeEmbedder(
            **options, embedding_snapshot_callback=observe,
            embedding_snapshot_epochs=preview_epochs(401),
        ).fit_transform(x)
        self.assertEqual([epoch for epoch, _ in frames], [20, 200, 400])
        self.assertFalse(np.array_equal(frames[0][1], frames[1][1]))
        np.testing.assert_array_equal(result, baseline)

    def test_transient_frames_are_ordered_bounded_and_generation_safe(self):
        cache = LiveEmbeddings(max_frames=2, max_bytes=100_000)
        g = cache.begin("one")
        other = cache.begin("two")
        source = np.arange(6, dtype=np.float32).reshape(3, 2)
        cache.publish("one", g, 20, 600, source)
        cache.publish("two", other, 20, 600, source)
        source[:] = 99
        first = cache.next("one", 0, None)
        self.assertEqual(first.epoch, 20)
        self.assertEqual(first.coordinates[0, 0], 0)
        self.assertFalse(first.coordinates.flags.writeable)
        cache.publish("one", g, 200, 600, source)
        cache.publish("one", g, 400, 600, source)
        self.assertEqual(cache.next("one", 20, g).epoch, 200)
        self.assertEqual(cache.next("one", 200, g).epoch, 400)
        self.assertIsNone(cache.next("one", 400, g))
        self.assertEqual(cache.next("two", 0, None).epoch, 20)
        restarted = cache.begin("one")
        cache.publish("one", g, 600, 600, source)
        self.assertIsNone(cache.next("one", 400, g))
        cache.publish("one", restarted, 20, 500, source)
        self.assertEqual(cache.next("one", 400, g).epoch, 20)
        cache.finish("one", g)
        self.assertEqual(cache.next("one", 0, None).generation, restarted)
        cache.finish("one", restarted)
        self.assertIsNone(cache.next("one", 0, None))

    def test_explorer_endpoint_returns_points_without_saving_preview(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = Store(Path(tmp))
            dataset = store.create_dataset("Preview", "text", [
                {"id": "a", "text": "first", "metadata": {"label": "one"}},
                {"id": "b", "text": "second", "metadata": {"label": "two"}},
            ])
            run = store.create_run(dataset["id"], {"estimator": {"n_epochs": 400}}, "Live")
            run_id = run["id"]
            live = LiveEmbeddings()
            generation = live.begin(run_id)
            with patch.object(main, "store", store), patch.object(main, "_live_embeddings", live):
                store.update_run(run_id, status="running")
                self.assertIsNone(main.preview_points(run_id))
                live.publish(run_id, generation, 20, 400, np.array([[0, 1], [2, 3]]))
                live.publish(run_id, generation, 200, 400, np.array([[3, 4], [5, 6]]))
                first = main.preview_points(run_id)
                self.assertEqual(first["epoch"], 20)
                self.assertEqual([p["id"] for p in first["points"]], ["a", "b"])
                self.assertEqual(first["points"][1]["metadata"], {"label": "two"})
                second = main.preview_points(run_id, first["epoch"], first["generation"])
                self.assertEqual(second["epoch"], 200)
                self.assertEqual(second["points"][1]["x"], 5)
                self.assertIsNone(store.run(run_id)["coordinate_path"])
                self.assertFalse((store.run_dir(run_id) / "coordinates.npy").exists())
                store.update_run(run_id, status="succeeded")
                self.assertIsNone(main.preview_points(run_id))
