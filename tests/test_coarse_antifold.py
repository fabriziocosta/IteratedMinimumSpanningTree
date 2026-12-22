from unittest.mock import patch

import numpy as np
import pytest
from scipy.sparse import csr_matrix
from sklearn.base import clone

from imste import IteratedMinimumSpanningTreeEmbedder
from imste._coarse_antifold import coarse_contact_triplets
from imste._hierarchy_grouping import refine_quotient_hierarchy


def test_contact_miner_distinguishes_fold_from_legitimate_bend_and_loop():
    t = np.arange(120, dtype=float)
    path = np.column_stack((t, np.zeros_like(t)))
    links = np.column_stack((np.arange(len(t)-1), np.arange(1,len(t))))
    folded = np.column_stack((np.minimum(t,119-t), .7*(t>=60)))
    bend = np.column_stack((np.cos(t/60), np.sin(t/60)))
    ring = np.column_stack((np.cos(t*np.pi/60), np.sin(t*np.pi/60)))
    folded_rows = coarse_contact_triplets(folded,path,links)
    assert len(folded_rows) > 80
    np.testing.assert_array_equal(folded_rows[:, [0, 2]],
                                  coarse_contact_triplets(folded,csr_matrix(path),links)[:, [0, 2]])
    assert len(coarse_contact_triplets(path,path,links)) == 0
    assert len(coarse_contact_triplets(bend,bend,links)) == 0
    assert len(coarse_contact_triplets(ring,ring,np.vstack((links,[119,0])))) == 0
    assert len(coarse_contact_triplets(folded,path,links[links[:,0]!=59])) == 0

    features = np.repeat(path,2,axis=0)
    groups = np.repeat(np.arange(len(path)),2)
    result = refine_quotient_hierarchy(folded,features,groups,random_state=42,antifold_weight=.25,edges=links)
    assert result["antifold_triplets"] > 80
    assert result["antifold_after"] < result["antifold_before"]


def test_weight_is_opt_in_and_only_reaches_finest_coarse_level():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(256,4))
    options = dict(n_levels=3,n_msts=1,n_epochs=1,multilevel_reduction_ratio=4,
                   random_state=1,device="cpu",neighbor_repair=False)
    default = IteratedMinimumSpanningTreeEmbedder(**options)
    assert default.get_params()["coarse_antifold_weight"]==0
    seen = []
    def tap(z,features,groups,**kw):
        seen.append((len(z),kw["antifold_weight"]))
        return refine_quotient_hierarchy(z,features,groups,**kw)

    with patch("imste._hierarchy_grouping.refine_quotient_hierarchy",side_effect=tap):
        clone(default).set_params(coarse_antifold_weight=.25).fit(X)
    assert seen == [(4,0), (16,0),(64,.25)]
    with pytest.raises(ValueError,match="coarse_antifold_weight"):
        default.set_params(coarse_antifold_weight=-.1).fit(X)
