"""Démo autonome du KNN (backend + interface), sans l'application principale.

Lancement, depuis la racine du dépôt :  streamlit run knn/demo_app.py

Elle montre comment une IHM se branche sur le KNN : la page ne fait qu'afficher et
appeler knn.backend. Le prétraitement ici est volontairement minimal (Min-Max appris
sur le Train) ; dans l'application, il viendra de l'étape Prétraitement.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # rend le paquet `knn` importable

import pandas as pd
import streamlit as st
from sklearn.datasets import load_breast_cancer, load_iris, load_wine
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

from knn import backend, ui

DATASETS = {"Iris": load_iris, "Vin": load_wine, "Cancer du sein": load_breast_cancer}


@st.cache_data
def load(name):
    data = DATASETS[name](as_frame=True)
    return data.data, pd.Series(data.target_names[data.target], name="classe")


@st.cache_data
def prepare(name, test_size, seed):
    """Découpage puis Min-Max appris sur le Train seulement (pas de fuite vers le Test)."""
    X, y = load(name)
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=seed)
    scaler = MinMaxScaler().fit(X_train_raw)
    to_df = lambda raw: pd.DataFrame(scaler.transform(raw), columns=X.columns)
    return (X_train_raw.reset_index(drop=True), to_df(X_train_raw), y_train.reset_index(drop=True),
            to_df(X_test_raw), y_test.reset_index(drop=True), scaler)


st.set_page_config(page_title="Démo KNN", layout="wide")
st.title("KNN : démo backend + interface")

c1, c2, c3 = st.columns(3)
name = c1.selectbox("Jeu de données", list(DATASETS))
train_pct = c2.slider("Part d'entraînement (%)", 50, 90, 80, 5)
seed = int(c3.number_input("Graine aléatoire", 0, 10000, 42))
X_train_raw, X_train, y_train, X_test, y_test, scaler = prepare(name, (100 - train_pct) / 100, seed)
st.caption(f"{len(X_train)} observations d'entraînement, {len(X_test)} de test. "
           "Prétraitement de la démo : Min-Max appris sur le Train.")

with st.container(border=True):
    st.subheader("Réglages")
    params = ui.settings()

with st.container(border=True):
    st.subheader("Choisir k automatiquement")
    ui.k_search(params, lambda: (X_train, y_train), signature=(name, train_pct, seed))

model = backend.train(X_train, y_train, params)
st.metric("Accuracy sur le Test", f"{accuracy_score(y_test, model.predict(X_test)):.1%}")

with st.container(border=True):
    st.subheader("Prédire une nouvelle observation")
    with st.form("predict"):
        columns = st.columns(3)
        observation = {c: columns[i % 3].number_input(c, value=float(X_train_raw[c].median()), format="%.4g")
                       for i, c in enumerate(X_train_raw.columns)}
        submitted = st.form_submit_button("Prédire", type="primary")
    if submitted:
        x = pd.DataFrame(scaler.transform(pd.DataFrame([observation])), columns=X_train.columns)
        label, probas = backend.predict_one(model, x)
        st.success(f"Classe prédite : **{label}**")
        st.bar_chart(pd.Series(probas, name="probabilité"))
        ui.neighbors(backend.neighbors_table(model, x, train_raw=X_train_raw))
