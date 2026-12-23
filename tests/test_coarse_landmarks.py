from unittest.mock import patch

import numpy as np
import pytest
from scipy.sparse import csr_matrix
from sklearn.base import clone

from imste import IteratedMinimumSpanningTreeEmbedder as IMSTE
from imste._coarse_landmarks import FadingGroupTranslations, align_group_layout, layout_coarse_landmarks
from imste._estimator import _place_expanded_groups


def test_landmarks_recover_nontrivial_layout_with_bounded_anchors():
    rng=np.random.default_rng(9)
    features=rng.normal(size=(160,4))
    groups=np.repeat(np.arange(40),4)
    z=rng.normal(size=(40,2))
    fitted,info=layout_coarse_landmarks(z,features,groups,power=.65,max_landmarks=13)
    assert info["landmarks"]==13 and info["landmark_groups"]==40
    assert info["landmark_loss_after"] < info["landmark_loss_before"]
    assert fitted.shape==z.shape and np.isfinite(fitted).all()
    sparse,_=layout_coarse_landmarks(z,csr_matrix(features),groups,power=.65,max_landmarks=13)
    np.testing.assert_allclose(fitted,sparse,atol=1e-7)
    assert layout_coarse_landmarks(z,np.ones_like(features),groups,power=.65) is None


def test_fade_shifts_whole_groups_only_and_stops_early():
    groups=np.repeat(np.arange(8),3)
    rng=np.random.default_rng(11)
    z=rng.normal(size=(24,2))
    target=rng.normal(size=(8,2))
    off=FadingGroupTranslations(groups,target,100,0.)
    anneal=FadingGroupTranslations(groups,target,100,.20)
    assert not off.schedule
    assert max(anneal.schedule)==20
    assert list(anneal.schedule.values())==sorted(anneal.schedule.values(),reverse=True)
    before=z.copy()
    start=min(anneal.schedule)
    anneal(z,start)
    assert not np.allclose(z,before)
    np.testing.assert_allclose(z[1::3]-z[::3],before[1::3]-before[::3],atol=1e-15)
    np.testing.assert_allclose(z[2::3]-z[::3],before[2::3]-before[::3],atol=1e-15)


def test_mst_hierarchy_is_unchanged_and_only_experimental_layout_skips_pca_placement():
    X=np.random.default_rng(5).normal(size=(144,5))
    basic=IMSTE(n_msts=1,n_levels=1,n_epochs=30,multilevel_reduction_ratio=8,
                device="cpu",random_state=2,coarse_landmark_layout=False,point_false_neighbor_repair=False)
    with patch("imste._estimator._place_expanded_groups",wraps=_place_expanded_groups) as original:
        basic.fit(X)
        assert original.call_count==1
        off=clone(basic).set_params(coarse_landmark_layout=True,coarse_landmark_fade=0).fit(X)
        on=clone(off).set_params(coarse_landmark_fade=.2).fit(X)
        assert original.call_count==1
    assert off.landmark_translation_updates_==0 and on.landmark_translation_updates_==6
    assert basic.multilevel_level_sizes_==off.multilevel_level_sizes_==on.multilevel_level_sizes_
    np.testing.assert_array_equal(basic.graph_edges_,on.graph_edges_)
    assert not np.allclose(off.embedding_,on.embedding_)
    bypass=clone(on).set_params(n_levels=0).fit(X)
    assert bypass.landmark_translation_updates_==0 and bypass.multilevel_level_sizes_==[]


@pytest.mark.parametrize("key,value",[
    ("coarse_landmark_layout",1),("coarse_landmark_power",0),("coarse_landmark_fade",1.1)
])
def test_validate_options(key,value):
    x=np.random.default_rng(21).normal(size=(16,2))
    with pytest.raises(ValueError,match=key):
        IMSTE(**{key:value},n_epochs=0).fit(x)


def test_local_chart_initialization_preserves_group_centers():
    from imste._coarse_landmarks import initialize_local_charts
    from imste._multilevel import aggregate_features_by_group

    rng = np.random.default_rng(7)
    groups = np.repeat(np.arange(8), 12)
    features = rng.normal(size=(96, 3)) + rng.normal(size=(8, 3))[groups]
    embedding = rng.normal(scale=.02, size=(96, 2)) + rng.normal(size=(8, 2))[groups]
    before = embedding.copy()
    expected = aggregate_features_by_group(before, groups)
    assert initialize_local_charts(embedding, features, groups, scale=.8) == 8
    assert not np.allclose(embedding, before)
    np.testing.assert_allclose(aggregate_features_by_group(embedding, groups), expected, atol=1e-14)
    sparse = before.copy()
    assert initialize_local_charts(sparse, csr_matrix(features), groups, scale=.8) == 8
    np.testing.assert_allclose(sparse, embedding, atol=1e-7)
