import argparse
import hashlib

import numpy as np
import pytest

from benchmarks.anchormap_compare import load_verified, metrics, positive_epochs, reference


def test_prepared_array_and_checksum(tmp_path):
    (tmp_path / "prepared").mkdir()
    path = tmp_path / "prepared" / "toy.npz"
    X = np.arange(80).reshape(40, 2)
    np.savez(path, X=X, y=np.arange(40) % 4)
    manifest = {"datasets": {"toy": {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                                     "shape": [40, 2], "labels": True}}}
    data, labels = load_verified(tmp_path, manifest, "toy")
    np.testing.assert_array_equal(data, X)
    np.testing.assert_array_equal(labels, np.arange(40) % 4)
    path.write_bytes(path.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="checksum failed"):
        load_verified(tmp_path, manifest, "toy")


def test_identical_embedding_preserves_neighbors_and_ambient_distances():
    X = np.random.default_rng(0).normal(size=(60, 2))
    result = metrics(X, X, reference(X, None))
    assert result["recall"] == 1
    assert result["lcmc"] == pytest.approx(1 - 10 / 59)
    assert result["distance_spearman"] == pytest.approx(1)
    assert result["trustworthiness"] == pytest.approx(1)
    assert result["continuity"] == pytest.approx(1)
    assert result["centroid_spearman"] is None


def test_epoch_override_accepts_larger_runs_without_cap():
    assert positive_epochs("2000") == 2000
    assert positive_epochs("100000") == 100000
    for invalid in ("0", "-1", "1.5", "nonnumeric"):
        with pytest.raises(argparse.ArgumentTypeError, match="positive whole number"):
            positive_epochs(invalid)
