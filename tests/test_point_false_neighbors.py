import numpy as np
import pytest
from imste import IteratedMinimumSpanningTreeEmbedder as IMSTE, false_neighbor_rate, repair_false_neighbors


def test_public_point_repair_reduces_a_fold_without_mutating_input():
    x = np.arange(40., dtype=float)[:, None]
    z = np.column_stack((np.minimum(x[:,0],39-x[:,0]),.1*(x[:,0]>=20)))
    saved = z.copy()
    r = repair_false_neighbors(x,z,n_neighbors=3,max_passes=20)
    np.testing.assert_array_equal(z,saved)
    assert r.before > 0 and r.after < r.before
    assert r.after == false_neighbor_rate(x,r.embedding,n_neighbors=3).false_mask.sum()


def test_identity_and_zero_pass_keep_coordinates():
    x = np.arange(25., dtype=float)[:, None]
    a = repair_false_neighbors(x,x,n_neighbors=3)
    assert a.passes == a.after == a.before == 0
    np.testing.assert_array_equal(a.embedding,x)
    y = x[::-1].copy()
    a = repair_false_neighbors(x,y,n_neighbors=3,max_passes=0)
    np.testing.assert_array_equal(a.embedding,y)
    with pytest.raises(ValueError,match="max_passes"):
        repair_false_neighbors(x,y,n_neighbors=3,max_passes=-1)


def test_default_recipe_and_point_repair_can_be_disabled():
    x=np.random.default_rng(19).normal(size=(132,4))
    a=IMSTE(random_state=23)
    assert (a.n_levels,a.n_msts,a.n_epochs,a.negative_ratio,a.learning_rate,a.lambda_rep)==(1,5,2000,2,.005,.15)
    assert a.coarse_landmark_layout and a.coarse_landmark_fade==0 and a.coarse_landmark_patch_scale==1.1
    a.fit(x)
    assert a.point_false_neighbor_repair_ is not None
    assert a.point_false_neighbor_repair_["after"] <= a.point_false_neighbor_repair_["before"]
    a.set_params(point_false_neighbor_max_samples=10).fit(x)
    assert a.point_false_neighbor_repair_ is None
