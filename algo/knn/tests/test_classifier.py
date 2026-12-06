"""Tests de l'algorithme (algo/knn/backend/classifier.py). Lancement : python -m pytest (depuis algo/knn/)."""
import numpy as np
import pytest
from sklearn.datasets import load_iris
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import MinMaxScaler

from algo.knn.backend.classifier import KNNClassifier, find_best_k


@pytest.fixture(scope="module")
def iris_split():
    X, y = load_iris(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=0)
    scaler = MinMaxScaler().fit(X_train)  # ajusté sur le Train seulement
    return scaler.transform(X_train), scaler.transform(X_test), y_train, y_test


# --------------------------------------------------------- comparaison scikit-learn
@pytest.mark.parametrize("k", [1, 3, 5, 7, 9])
@pytest.mark.parametrize("metric,p", [("euclidean", 2), ("manhattan", 1), ("minkowski", 3)])
@pytest.mark.parametrize("weights", ["uniform", "distance"])
def test_same_results_as_sklearn(iris_split, k, metric, p, weights):
    X_train, X_test, y_train, _ = iris_split
    ours = KNNClassifier(k=k, metric=metric, p=p, weights=weights).fit(X_train, y_train)
    ref = KNeighborsClassifier(n_neighbors=k, metric="minkowski", p=p, weights=weights).fit(X_train, y_train)
    np.testing.assert_array_equal(ours.predict(X_test), ref.predict(X_test))
    np.testing.assert_allclose(ours.predict_proba(X_test), ref.predict_proba(X_test))


def test_good_accuracy_on_iris(iris_split):
    X_train, X_test, y_train, y_test = iris_split
    assert np.mean(KNNClassifier(k=5).fit(X_train, y_train).predict(X_test) == y_test) >= 0.9


def test_k1_on_train_is_perfect(iris_split):
    X_train, _, y_train, _ = iris_split
    assert np.mean(KNNClassifier(k=1).fit(X_train, y_train).predict(X_train) == y_train) == 1.0


# ------------------------------------------------------------------ distances
@pytest.mark.parametrize("metric,p,expected",
                         [("euclidean", 2, 5.0), ("manhattan", 1, 7.0),
                          ("minkowski", 3, 91 ** (1 / 3)), ("minkowski", 1, 7.0)])
def test_distances_by_hand(metric, p, expected):
    model = KNNClassifier(k=1, metric=metric, p=p).fit([[3, 4]], ["A"])
    _, dist = model.kneighbors([0, 0])
    assert dist[0] == pytest.approx(expected)


def test_kneighbors_sorted_nearest_first():
    model = KNNClassifier(k=3).fit([[10], [1], [5], [2]], ["a", "b", "c", "d"])
    idx, dist = model.kneighbors([0])
    np.testing.assert_array_equal(idx, [1, 3, 2])
    np.testing.assert_allclose(dist, [1, 2, 5])


# ----------------------------------------------------------------- pondération
def test_distance_weighting_exact_match_wins():
    model = KNNClassifier(k=4, weights="distance").fit([[0, 0], [1, 1], [1, 1.1], [0.9, 1]],
                                                       ["rouge", "bleu", "bleu", "bleu"])
    assert model.predict([[0, 0]])[0] == "rouge"
    np.testing.assert_allclose(model.predict_proba([[0, 0]])[0], [0.0, 1.0])  # classes : bleu, rouge


def test_distance_weighting_changes_the_vote():
    X, y = [[0.1], [5], [6]], ["A", "B", "B"]  # 1 voisin A très proche contre 2 B lointains
    assert KNNClassifier(k=3, weights="uniform").fit(X, y).predict([[0]])[0] == "B"
    assert KNNClassifier(k=3, weights="distance").fit(X, y).predict([[0]])[0] == "A"


def test_probabilities_sum_to_one(iris_split):
    X_train, X_test, y_train, _ = iris_split
    for weights in ("uniform", "distance"):
        proba = KNNClassifier(k=6, weights=weights).fit(X_train, y_train).predict_proba(X_test)
        np.testing.assert_allclose(proba.sum(axis=1), 1.0)


# ----------------------------------------------------------------- égalités
def test_tie_broken_by_smallest_total_distance():
    # 1 voix A (distance 2) contre 1 voix B (distance 1) : B
    assert KNNClassifier(k=2).fit([[0], [3]], ["A", "B"]).predict([[2]])[0] == "B"


@pytest.mark.parametrize("near_far,middle", [("A", "B"), ("B", "A")])
def test_tie_broken_by_nearest_neighbor(near_far, middle):
    # 2 voix chacune, mêmes sommes de distances (1+4 = 2+3) : classe du voisin le plus proche
    model = KNNClassifier(k=4).fit([[1], [4], [2], [3]], [near_far, near_far, middle, middle])
    assert model.predict([[0]])[0] == near_far


# ----------------------------------------------------------------- validation
@pytest.mark.parametrize("kwargs", [{"k": 0}, {"k": -3}, {"k": 2.5}, {"metric": "cosine"},
                                    {"weights": "gaussian"}, {"metric": "minkowski", "p": 0.5}])
def test_invalid_parameters(kwargs):
    with pytest.raises(ValueError):
        KNNClassifier(**kwargs)


def test_k_larger_than_train():
    with pytest.raises(ValueError, match="k"):
        KNNClassifier(k=10).fit([[0], [1], [2]], [0, 1, 0])


def test_predict_before_fit():
    with pytest.raises(RuntimeError):
        KNNClassifier().predict([[0, 0]])


def test_wrong_number_of_features():
    model = KNNClassifier(k=1).fit([[0, 0], [1, 1]], [0, 1])
    with pytest.raises(ValueError, match="attributs"):
        model.predict([[0, 0, 0]])


def test_missing_values_rejected():
    with pytest.raises(ValueError, match="manquantes"):
        KNNClassifier(k=1).fit([[0, np.nan], [1, 1]], [0, 1])


def test_accepts_dataframes(iris_split):
    import pandas as pd
    X_train, X_test, y_train, _ = iris_split
    a = KNNClassifier(k=5).fit(pd.DataFrame(X_train), pd.Series(y_train)).predict(pd.DataFrame(X_test))
    b = KNNClassifier(k=5).fit(X_train, y_train).predict(X_test)
    np.testing.assert_array_equal(a, b)


# ----------------------------------------------------------------- find_best_k
def test_find_best_k_matches_brute_force(iris_split):
    """La version rapide (distances calculées une fois) donne les mêmes scores qu'un modèle par k."""
    X_train, _, y_train, _ = iris_split
    k_values = [1, 2, 3, 4, 5, 8, 11]
    best_k, scores = find_best_k(X_train, y_train, k_values=k_values, weights="distance", random_state=7)
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=7).split(X_train, y_train)
    folds = list(folds)
    for k in k_values:
        correct = sum((KNNClassifier(k=k, weights="distance").fit(X_train[tr], y_train[tr])
                       .predict(X_train[va]) == y_train[va]).sum() for tr, va in folds)
        assert scores[k] == pytest.approx(correct / len(y_train))
    assert scores[best_k] == max(scores.values())


def test_find_best_k_default_range(iris_split):
    X_train, _, y_train, _ = iris_split
    _, scores = find_best_k(X_train, y_train)
    assert list(scores) == list(range(1, int(np.sqrt(len(X_train))) + 1))


def test_find_best_k_prefers_smallest_on_tie():
    rng = np.random.default_rng(0)
    X = np.array([[0, 0]] * 6 + [[10, 10]] * 6, dtype=float) + rng.normal(0, 0.01, (12, 2))
    best_k, scores = find_best_k(X, [0] * 6 + [1] * 6, k_values=[1, 3, 5], cv=3)
    assert best_k == 1 and set(scores.values()) == {1.0}


def test_find_best_k_drops_k_too_large():
    X, y = np.arange(10, dtype=float).reshape(-1, 1), [0] * 5 + [1] * 5
    _, scores = find_best_k(X, y, k_values=range(1, 50), cv=5)
    assert max(scores) == 8  # 5 plis : 8 observations d'entraînement par pli
