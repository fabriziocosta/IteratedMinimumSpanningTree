import numpy as np


def test_sampled_mst_schedule_preserves_backbone_and_caps_ranks():
    from imste._optimizer import _active_edges_for_rank_epoch

    ranks = np.repeat(np.arange(1, 8), 3)
    selected = np.zeros(8, dtype=bool)
    selected[[1, 3, 6]] = True
    active = _active_edges_for_rank_epoch(
        np.arange(len(ranks)), np.arange(0, 22, 3), np.zeros(8, dtype=np.int64),
        11, True, 7, np.empty(len(ranks), dtype=np.int64), selected,
    )
    np.testing.assert_array_equal(np.sort(ranks[active]), [1, 1, 1, 3, 3, 3, 6, 6, 6])


def test_cpu_estimator_sampling_is_repeatable():
    from imste import IteratedMinimumSpanningTreeEmbedder

    X = np.random.default_rng(7).normal(size=(72, 4)).astype(np.float32)
    options = dict(n_msts=5, n_epochs=8, device="cpu", random_state=7,
                   mst_neighbors=20, mst_neighbor_backend="pynndescent",
                   sampled_msts_per_epoch=3, mst_sampling_threshold=0)
    first = IteratedMinimumSpanningTreeEmbedder(**options).fit(X)
    second = IteratedMinimumSpanningTreeEmbedder(**options).fit(X)
    assert first.get_params()["sampled_msts_per_epoch"] == 3
    assert np.unique(first.graph_ranks_).size == 5
    np.testing.assert_array_equal(first.embedding_, second.embedding_)


def test_original_rank_schedule_when_selection_is_empty():
    from imste._optimizer import _active_edges_for_rank_epoch, active_edges_for_epoch

    ranks = np.repeat(np.arange(1, 5), 3)
    phases = np.array([0, 0, 1, 1, 2], dtype=np.int64)
    for epoch in range(12):
        actual = _active_edges_for_rank_epoch(
            np.arange(len(ranks)), np.arange(0, 13, 3), phases,
            epoch, True, 7, np.empty(len(ranks), dtype=np.int64),
            np.empty(0, dtype=bool),
        )
        np.testing.assert_array_equal(np.sort(actual), active_edges_for_epoch(ranks, epoch, phases))


def test_autosampling_defaults_and_opt_out():
    from imste import IteratedMinimumSpanningTreeEmbedder as Embedder

    for count in (5, 10):
        assert Embedder(n_msts=count)._mst_sampling_budget(True) is None
    for count in (11, 100):
        assert Embedder(n_msts=count)._mst_sampling_budget(True) == 5
    assert Embedder(n_msts=100, use_mst_sampling=False)._mst_sampling_budget(True) is None
    assert Embedder(n_msts=100)._mst_sampling_budget(False) is None
    assert Embedder(n_msts=30, mst_sampling_threshold=12,
                    sampled_msts_per_epoch=7)._mst_sampling_budget(True) == 7
