import numpy as np
from unittest.mock import patch

from imste import IteratedMinimumSpanningTreeEmbedder as IMSTE
from imste._estimator import _place_expanded_groups


def test_legacy_places_groups_once_before_unrestricted_final_fit():
    x = np.random.default_rng(4).normal(size=(256, 5))
    model = IMSTE(coarse_landmark_layout=False, n_epochs=3000, negative_ratio=5)
    assert (model.n_levels, model.n_msts, model.n_epochs, model.negative_ratio,
            model.multilevel_reduction_ratio, model.device, model.neighbor_repair) == (
                1, 5, 3000, 5, 32, "cpu", False)
    placements = []
    finals = []

    def place(coordinates, features, groups, seed):
        before = coordinates.copy()
        _place_expanded_groups(coordinates, features, groups, seed)
        assert np.unique(groups).size >= 4
        assert not np.allclose(before, coordinates)
        for group in np.unique(groups):
            rows = groups == group
            np.testing.assert_allclose(
                (coordinates[rows] - before[rows]),
                np.broadcast_to((coordinates[rows] - before[rows])[0], (rows.sum(), 2)),
                atol=1e-6,
            )
        placements.append(coordinates.copy())

    def optimizer(coordinates, edges, ranks, **kwargs):
        if kwargs["n_epochs"] == 3000:
            finals.append(coordinates.copy())

    with (patch("imste._estimator._place_expanded_groups", side_effect=place),
          patch("imste._estimator.optimize_embedding", side_effect=optimizer)):
        model.fit(x)
        assert len(model.multilevel_level_sizes_) == 1
        assert len(placements) == len(finals) == 1
        np.testing.assert_array_equal(placements[0], finals[0])
        model.set_params(group_pca_init=False).fit(x)
        assert len(placements) == 1
        assert not np.allclose(finals[1], finals[0])
