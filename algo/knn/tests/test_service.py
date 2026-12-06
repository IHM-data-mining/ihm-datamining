"""Tests de la façade backend (algo/knn/backend/service.py) appelée par l'interface."""
import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

from algo.knn import backend
from algo.knn.backend.classifier import KNNClassifier


@pytest.fixture(scope="module")
def iris():
    data = load_iris(as_frame=True)
    X, y = data.data, pd.Series(data.target_names[data.target])
    X_raw, X_test_raw, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=0)
    scaler = MinMaxScaler().fit(X_raw)
    as_df = lambda raw: pd.DataFrame(scaler.transform(raw), columns=X.columns)
    return {"X_raw": X_raw.reset_index(drop=True), "X": as_df(X_raw), "y": y_train.reset_index(drop=True),
            "X_test": as_df(X_test_raw), "y_test": y_test.reset_index(drop=True)}


def test_create_model_defaults_and_aliases():
    assert backend.create_model({}).get_params() == {"k": 5, "metric": "euclidean", "p": 2, "weights": "uniform"}
    assert backend.create_model({"n_neighbors": 7}).k == 7  # nom scikit-learn accepté
    with pytest.raises(ValueError, match="inconnu"):
        backend.create_model({"k": 3, "algorithm": "ball_tree"})


def test_train_and_predict_one(iris):
    model = backend.train(iris["X"], iris["y"], {"k": 5})
    assert isinstance(model, KNNClassifier)
    assert np.mean(model.predict(iris["X_test"].to_numpy()) == iris["y_test"]) >= 0.9
    label, probas = backend.predict_one(model, iris["X_test"].iloc[[0]])
    assert label == iris["y_test"][0]
    assert set(probas) == {"setosa", "versicolor", "virginica"}
    assert sum(probas.values()) == pytest.approx(1.0)


def test_predict_one_rejects_several_rows(iris):
    model = backend.train(iris["X"], iris["y"], {"k": 3})
    with pytest.raises(ValueError, match="une seule"):
        backend.predict_one(model, iris["X_test"].iloc[:2])


@pytest.mark.parametrize("bad,message", [
    (pd.DataFrame({"age": [1.0, 2.0], "ville": ["Alger", "Oran"]}), "encodez ces colonnes"),
    (pd.DataFrame({"age": [1.0, 2.0], "fumeur": [True, False]}), "encodez ces colonnes"),
    (pd.DataFrame({"age": [1.0, np.nan], "taille": [1.0, 2.0]}), "manquantes"),
    (pd.DataFrame({"age": [1.0, np.inf]}), "infinies"),
])
def test_unusable_data_is_explained(bad, message):
    with pytest.raises(ValueError, match=message):
        backend.train(bad, ["a", "b"], {"k": 1})


def test_k_curve(iris):
    result = backend.k_curve(iris["X"], iris["y"], {"metric": "manhattan", "weights": "distance"}, k_max=20)
    assert list(result["scores"]) == list(range(1, 21))
    assert result["scores"][result["best_k"]] == max(result["scores"].values())


def test_neighbors_table_with_raw_rows(iris):
    model = backend.train(iris["X"], iris["y"], {"k": 4, "weights": "distance"})
    table = backend.neighbors_table(model, iris["X_test"].iloc[[0]], train_raw=iris["X_raw"])
    assert list(table.columns) == ["Rang", *iris["X_raw"].columns, "Classe", "Distance", "Poids du vote"]
    assert len(table) == 4 and table["Distance"].is_monotonic_increasing
    # Les valeurs affichées sont les valeurs BRUTES des voisins renvoyés par le modèle
    idx, _ = model.kneighbors(iris["X_test"].iloc[[0]].to_numpy())
    pd.testing.assert_frame_equal(table[iris["X_raw"].columns], iris["X_raw"].iloc[idx].reset_index(drop=True))


def test_neighbors_table_without_raw_rows_and_encoded_classes():
    model = backend.train(np.array([[0.0], [1.0], [5.0]]), np.array([0, 0, 1]), {"k": 2})
    table = backend.neighbors_table(model, [[0.2]], class_names=["non", "oui"], feature_names=["age"])
    assert list(table["Classe"]) == ["non", "non"]
    assert list(table["age"]) == [0.0, 1.0]


def test_neighbors_table_rejects_misaligned_raw_rows(iris):
    model = backend.train(iris["X"], iris["y"], {"k": 3})
    with pytest.raises(ValueError, match="lignes"):
        backend.neighbors_table(model, iris["X_test"].iloc[[0]], train_raw=iris["X_raw"].iloc[:10])
