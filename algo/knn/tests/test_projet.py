"""Tests du branchement du KNN sur le pipeline du projet (algo/knn/backend/projet.py)."""
import numpy as np
import pytest
from sklearn.neighbors import KNeighborsClassifier

from algo.naivep.Naiv import naive_bayes_depuis_data
from algo.knn.backend import projet as knn
from src import preprocessing as pp
from src.evaluation import comparer
from tests.sample_data import make_dirty_dataset

ROW = {"age": 60, "income": 3000, "weight": 70, "smoker": 1, "sex": "Female ", "city": "ORAN", "level": "High"}


def _data(**kwargs):
    df = pp.clean_categorical_values(pp.drop_duplicates(make_dirty_dataset()), ["sex", "city"])
    options = {"encoding": "onehot", "outliers": "cap", "scaling": "minmax", **kwargs}
    return pp.prepare_train_test(df, "risk", pp.Preprocessor(**options))


@pytest.fixture(scope="module")
def data():
    return _data()


def test_same_shape_as_other_algorithms(data):
    res = knn.knn_depuis_data(data, {"k": 5}, figures=True)
    nb = naive_bayes_depuis_data(data, figures=False)["gaussian"]
    assert set(nb) <= set(res)                                    # mêmes clés que Naïve Bayes
    assert set(res["metriques"]) == {"accuracy", "precision", "recall", "f1"}
    assert list(res["matrice_confusion"].index) == data.class_names   # vrais noms, pas 0/1/2
    assert set(res["figures"]) == {"metriques", "confusion", "roc"}
    assert res["nom"] == "KNN (k=5)" and res["params"]["k"] == 5


def test_same_accuracy_as_sklearn(data):
    res = knn.knn_depuis_data(data, {"k": 7, "weights": "distance"}, figures=False)
    ref = KNeighborsClassifier(n_neighbors=7, weights="distance").fit(data.X_train, data.y_train)
    assert res["metriques"]["accuracy"] == pytest.approx(np.mean(ref.predict(data.X_test) == data.y_test))


def test_compare_with_naive_bayes(data):
    nb = naive_bayes_depuis_data(data, figures=False)
    comp = comparer([knn.knn_depuis_data(data, figures=False), nb["categorical"], nb["gaussian"]])
    assert list(comp["tableau"].index) == ["KNN (k=5)", "CategoricalNB", "GaussianNB"]
    assert comp["meilleur"] in comp["tableau"].index


def test_predict_raw_row(data):
    model = knn.entrainer_depuis_data(data, {"k": 5})
    label, probas = knn.predire(model, data, ROW)
    assert label in data.class_names
    assert list(probas.columns) == data.class_names
    assert probas.iloc[0].sum() == pytest.approx(1.0)


def test_neighbors_of_raw_row(data):
    model = knn.entrainer_depuis_data(data, {"k": 6})
    table = knn.voisins(model, data, ROW)
    assert len(table) == 6 and table["Distance"].is_monotonic_increasing
    assert set(table["Classe"]) <= set(data.class_names)
    assert {"sex", "city", "level"} <= set(table.columns)         # valeurs BRUTES du Train


def test_neighbors_after_outlier_removal():
    data = _data(outliers="remove")
    assert data.preprocessor.removed_rows_ > 0
    assert len(data.X_train_raw) == len(data.X_train)             # brut et prétraité restent alignés
    model = knn.entrainer_depuis_data(data, {"k": 3})
    idx, _ = model.kneighbors(data.transform_new(ROW))
    table = knn.voisins(model, data, ROW)
    assert list(table["sex"]) == list(data.X_train_raw["sex"].iloc[idx])


def test_k_curve_on_train_only(data):
    curve = knn.k_curve_depuis_data(data, {"metric": "manhattan"}, k_max=15)
    assert list(curve["scores"]) == list(range(1, 16))


def test_warnings():
    assert knn.avertissements(_data()) == []
    assert "normalisation" in knn.avertissements(_data(scaling="none"))[0]
    msg = knn.avertissements(_data(ordinal_orders={"level": ["Low", "Medium", "High"]}))
    assert len(msg) == 1 and "level" in msg[0]


def test_k_curve_figure(data):
    import matplotlib.figure

    curve = knn.k_curve_depuis_data(data, k_max=10)
    fig = knn.figure_k_curve(curve["scores"], curve["best_k"], current_k=3)
    assert isinstance(fig, matplotlib.figure.Figure)
