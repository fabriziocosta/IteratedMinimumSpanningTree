import numpy as np
import pytest

from notebooks.anchormap_benchmark import anchormap_inputs as a
from notebooks.anchormap_benchmark import benchmark_common as bc


def test_reference_manifest():
    assert list(map(len, a.SPLITS.values())) == [32, 32, 7]
    assert len(set(a.ALL)) == 71
    assert "dilbert" in a.SPLITS["test"] and "llm_news20" in a.SPLITS["validation"]


def test_missing_and_ready(tmp_path, monkeypatch):
    monkeypatch.setenv("IMSTE_ANCHORMAP_DATA", str(tmp_path))
    monkeypatch.setenv("IMSTE_BENCH_DATASETS", "all")
    with pytest.raises(FileNotFoundError, match="71 selected"):
        a.select(())
    p = a.input_file("digits")
    p.parent.mkdir()
    X = np.arange(400, dtype=np.float32).reshape(100, 4)
    y = np.arange(100) % 3
    np.savez(p, X=X, y=y)
    monkeypatch.setenv("IMSTE_BENCH_DATASETS", "ready")
    assert a.select(()) == ("anchor__digits",)
    XX, yy = bc.load_dataset("anchor__digits", 70, seed=3)
    assert len(XX) == len(yy) == 70
    np.testing.assert_array_equal(yy, y[(XX[:, 0] / 4).astype(int)])


def test_output_tag_distinguishes_sizes_and_legacy(monkeypatch):
    names = ("anchor__digits",)
    monkeypatch.delenv("IMSTE_BENCH_MAX_POINTS", raising=False)
    base = a.result_suffix("smoke", names)
    monkeypatch.setenv("IMSTE_BENCH_MAX_POINTS", "100")
    assert a.point_cap(300) == 100
    assert a.result_suffix("smoke", names) != base
    assert a.result_suffix("smoke", ("digits",)) == "smoke"


def test_nonfinite_and_color_bins(tmp_path, monkeypatch):
    monkeypatch.setenv("IMSTE_ANCHORMAP_DATA", str(tmp_path))
    path = a.input_file("swissroll")
    path.parent.mkdir()
    np.savez(path, X=np.ones((10, 3)), y=np.arange(10))
    assert a.load("swissroll")[1] is None
    np.savez(path, X=np.full((10, 3), np.nan))
    with pytest.raises(ValueError, match="nonfinite"):
        a.load("swissroll")


def test_rebuilt_requires_opt_in(tmp_path, monkeypatch):
    monkeypatch.setenv("IMSTE_ANCHORMAP_DATA", str(tmp_path))
    monkeypatch.setenv("IMSTE_BENCH_DATASETS", "cifar10")
    monkeypatch.delenv("IMSTE_ANCHORMAP_ALLOW_REBUILT", raising=False)
    p = a.input_file("cifar10", rebuilt=True)
    p.parent.mkdir()
    np.savez(p, X=np.ones((60, 3), dtype=np.float32))
    with pytest.raises(FileNotFoundError):
        a.select(())
    monkeypatch.setenv("IMSTE_ANCHORMAP_ALLOW_REBUILT", "1")
    assert a.select(()) == ("anchor_rebuilt__cifar10",)
    assert bc.load_dataset("anchor_rebuilt__cifar10")[0].shape == (60, 3)


def test_editable_local_selection_overrides_environment(monkeypatch):
    monkeypatch.setenv("IMSTE_BENCH_DATASETS", "all")
    assert a.select((), ["local:pbmc3k", "local:swissroll"]) == ("pbmc3k", "swissroll")
    with pytest.raises(ValueError, match="Unknown local"):
        a.select((), "local:invalid")
