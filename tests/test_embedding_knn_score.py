import numpy as np
import pytest
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier

from imste import embedding_knn_balanced_accuracy


def test_separated_classes_have_perfect_balanced_accuracy():
    y = np.repeat(["a", "b", "c"], [30, 20, 10])
    coordinates = np.column_stack([np.repeat([0, 10, 20], [30, 20, 10]), np.arange(60) / 100])
    assert embedding_knn_balanced_accuracy(coordinates, y) == 1.0


def test_matches_explicit_held_out_fold_computation():
    rng = np.random.default_rng(1286)
    x = rng.normal(size=(90, 2))
    y = np.repeat([0, 1, 2], [50, 25, 15])
    expected = np.mean([
        balanced_accuracy_score(y[test], KNeighborsClassifier(n_neighbors=5).fit(x[train], y[train]).predict(x[test]))
        for train, test in StratifiedKFold(5, shuffle=True, random_state=11).split(x, y)
    ])
    assert embedding_knn_balanced_accuracy(x, y, random_state=11) == pytest.approx(expected)


def test_cannot_score_missing_classes_or_unaligned_rows():
    x = np.zeros((20, 2))
    with pytest.raises(ValueError, match="examples in each class"):
        embedding_knn_balanced_accuracy(x, [0] * 16 + [1] * 4)
    with pytest.raises(ValueError, match="align"):
        embedding_knn_balanced_accuracy(x, [0, 1])
