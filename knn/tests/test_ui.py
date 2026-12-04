"""Tests de l'interface : la démo est exécutée sans navigateur (streamlit.testing)."""
from pathlib import Path

import pytest

AppTest = pytest.importorskip("streamlit.testing.v1").AppTest
DEMO = str(Path(__file__).resolve().parents[1] / "demo_app.py")


@pytest.fixture
def app():
    at = AppTest.from_file(DEMO, default_timeout=60)
    at.run()
    assert not at.exception
    return at


def test_demo_starts_with_default_settings(app):
    assert app.slider(key="knn_k").value == 5
    assert app.selectbox(key="knn_metric").value == "euclidean"
    assert "Accuracy sur le Test" in [m.label for m in app.metric]


def test_minkowski_shows_p(app):
    assert not [n for n in app.number_input if n.key == "knn_p"]
    app.selectbox(key="knn_metric").set_value("minkowski").run()
    assert app.number_input(key="knn_p").value == 3.0


def test_best_k_search_moves_the_slider(app):
    app.button(key="knn_k_btn").click().run()
    assert not app.exception
    curve = app.session_state["knn_curve"]
    assert "error" not in curve
    assert app.slider(key="knn_k").value == curve["best_k"]
    assert any("Meilleur k" in c.value for c in app.caption)


def test_changing_settings_marks_curve_outdated(app):
    app.button(key="knn_k_btn").click().run()
    app.selectbox(key="knn_weights").set_value("distance").run()
    assert any("ont changé" in c.value for c in app.caption)


def test_prediction_shows_neighbors(app):
    app.slider(key="knn_k").set_value(7).run()
    app.button[-1].click().run()  # bouton « Prédire » du formulaire
    assert not app.exception
    assert any("Classe prédite" in s.value for s in app.success)
    assert len(app.dataframe[-1].value) == 7
