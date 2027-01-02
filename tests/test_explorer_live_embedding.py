"""The Explorer's live snapshots are transient and do not change fitting."""
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import pytest
from fastapi import BackgroundTasks, HTTPException

from imste import IteratedMinimumSpanningTreeEmbedder
from webapp.backend.app.live_embedding import LiveEmbeddings, preview_epochs
from webapp.backend.app.local_refinement import refinement_checkpoints
from webapp.backend.app import main
from webapp.backend.app.store import Store


class LiveEmbeddingTests(unittest.TestCase):
    def test_exact_checkpoint_cadence_and_independent_optimizer_copy(self):
        self.assertEqual(preview_epochs(2000, 0), ())
        self.assertEqual(preview_epochs(2000), (500, 1000, 1500, 2000))
        self.assertEqual(preview_epochs(401), (101, 201, 301, 401))
        self.assertEqual(preview_epochs(2000, 1), (2000,))
        self.assertEqual(preview_epochs(3, 8), (1, 2, 3))
        self.assertEqual(preview_epochs(17, 8), (3, 5, 7, 9, 11, 13, 15, 17))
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
        self.assertEqual([epoch for epoch, _ in frames], [101, 201, 301, 401])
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

    def test_completed_replay_retains_order_but_expires_and_respects_budget(self):
        cache = LiveEmbeddings(max_frames=8, max_bytes=96, retention_seconds=10)
        coords = np.zeros((2, 2), dtype=np.float32)
        with patch("webapp.backend.app.live_embedding.monotonic", return_value=100):
            g = cache.begin("first")
            for epoch in (5, 10, 15, 20):
                cache.publish("first", g, epoch, 20, coords)
            cache.finish("first", g, retain=True)
            after = 0
            for epoch in (5, 10, 15, 20):
                frame = cache.next("first", after, g)
                self.assertEqual(frame.epoch, epoch)
                after = epoch
            second = cache.begin("second")
            for epoch in (10, 20, 30):
                cache.publish("second", second, epoch, 30, coords)
            cache.finish("second", second, retain=True)
            # 64 + 48 bytes exceeds the shared 96-byte completed budget.
            self.assertIsNone(cache.next("first", 0, g))
            self.assertEqual(cache.next("second", 0, second).epoch, 10)
        with patch("webapp.backend.app.live_embedding.monotonic", return_value=111):
            self.assertIsNone(cache.next("second", 0, second))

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
                self.assertEqual(main.preview_points(run_id, replay=True)["epoch"], 20)

def test_real_create_map_observes_selected_milestones_and_zero(tmp_path, monkeypatch):
    store = Store(tmp_path)
    monkeypatch.setattr(main, "store", store)
    live = LiveEmbeddings()
    monkeypatch.setattr(main, "_live_embeddings", live)
    x = np.random.default_rng(9).normal(size=(32, 4))
    dataset = store.create_dataset("Transitions", "tabular",
                                   [{"id": str(i), "vector": row.tolist()} for i, row in enumerate(x)])
    prep = main.start_preprocess(dataset["id"], BackgroundTasks(), {"vectorizer": {}})
    main._run_preprocess(prep["id"])
    settings = {
        "preprocess_id": prep["id"],
        "estimator": {"n_msts": 1, "n_epochs": 17, "n_levels": 0, "random_state": 42,
                      "device": "cpu", "mst_method": "prim", "negative_ratio": 1},
    }

    for invalid in (True, -1, 9, 2.5, "4"):
        with pytest.raises(HTTPException, match="Embedding transitions"):
            main.create_run(dataset["id"], BackgroundTasks(), {**settings, "embedding_transitions": invalid})

    events = []
    published = []
    publish = live.publish

    def observe(run_id, generation, epoch, total, coordinates, **kwargs):
        previous = len(events)
        publish(run_id, generation, epoch, total, coordinates, **kwargs)
        frame = main.preview_points(run_id, generation=generation, after_frame=previous)
        assert frame["sequence"] == previous + 1
        assert frame["epoch"] == epoch
        assert len(frame["points"]) == len(x)
        assert store.run(run_id)["coordinate_path"] is None
        events.append((frame["stage"], epoch, frame["step"], frame["stage_steps"]))
        published.append(coordinates.copy())

    monkeypatch.setattr(live, "publish", observe)

    def fit(transitions):
        events.clear()
        published.clear()
        run = main.create_run(dataset["id"], BackgroundTasks(),
                              {**settings, "embedding_transitions": transitions})
        assert run["settings"]["embedding_transitions"] == transitions
        assert "embedding_transitions" not in run["settings"]["estimator"]
        main._run_fit(run["id"])
        result = store.run(run["id"])
        assert result["status"] == "succeeded", result["error"]
        assert result["settings"]["local_refinement_result"]["applied"]
        expected = []
        for stage, epochs in (("optimization", preview_epochs(17, transitions)),
                              ("refinement", refinement_checkpoints(transitions))):
            expected.extend((stage, epoch, i + 1, len(epochs)) for i, epoch in enumerate(epochs))
        assert events == expected
        if expected:
            assert not np.array_equal(published[-2], published[-1])
            np.testing.assert_array_equal(np.asarray(published[-1], dtype=np.float32),
                                          np.load(result["coordinate_path"]))
        assert main.preview_points(run["id"]) is None
        replayed = []
        while True:
            frame = main.preview_points(run["id"], generation=live.next(run["id"], 0, None).generation if replayed else None,
                                        replay=True, after_frame=len(replayed))
            if frame is None:
                break
            replayed.append((frame["stage"], frame["epoch"], frame["step"], frame["stage_steps"]))
        assert replayed == expected
        return np.load(result["coordinate_path"])

    np.testing.assert_array_equal(fit(8), fit(0))

def test_checkpoint_cursor_spans_optimization_and_refinement_with_overlapping_epochs():
    cache = LiveEmbeddings()
    gen = cache.begin("multi")
    coords = np.arange(6).reshape(3, 2)
    cache.publish("multi", gen, 500, 1000, coords, step=1, stage_steps=2)
    cache.publish("multi", gen, 1000, 1000, coords + 1, step=2, stage_steps=2)
    cache.publish("multi", gen, 859, 1720, coords + 2, stage="refinement", step=1, stage_steps=2)
    cache.publish("multi", gen, 1720, 1720, coords + 3, stage="refinement", step=2, stage_steps=2)
    cache.finish("multi", gen, retain=True)
    frames = [cache.next("multi", 0, gen, after_sequence=seq) for seq in range(4)]
    assert [(f.stage, f.epoch) for f in frames] == [("optimization", 500), ("optimization", 1000),
                                                   ("refinement", 859), ("refinement", 1720)]
    assert [f.sequence for f in frames] == [1, 2, 3, 4]
    assert cache.next("multi", 0, gen, after_sequence=4) is None
