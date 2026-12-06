"""Backend KNN : les fonctions que l'interface appelle. Aucune dépendance à une interface.

Contrat avec le reste de l'application :
    - X (Train, Test ou nouvelle observation) arrive DÉJÀ prétraité : numérique,
      sans valeurs manquantes, mis à l'échelle. Le prétraitement est appris sur le Train.
    - y contient les classes (texte ou entiers).
    - Les paramètres viennent de l'interface sous forme de dictionnaire
      {"k", "metric", "p", "weights"} ("n_neighbors" est accepté à la place de "k").
"""
import numpy as np
import pandas as pd

from .classifier import KNNClassifier, find_best_k

DEFAULT_PARAMS = {"k": 5, "metric": "euclidean", "p": 2, "weights": "uniform"}


def _clean_params(params: dict) -> dict:
    params = dict(params or {})
    if "n_neighbors" in params:  # nom utilisé par scikit-learn
        params["k"] = params.pop("n_neighbors")
    unknown = set(params) - set(DEFAULT_PARAMS)
    if unknown:
        raise ValueError(f"Paramètre(s) KNN inconnu(s) : {', '.join(sorted(unknown))}")
    return {**DEFAULT_PARAMS, **params}


def check_features(X):
    """Vérifie que X est utilisable par KNN et explique quoi faire sinon."""
    if isinstance(X, pd.DataFrame):
        text = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c]) or pd.api.types.is_bool_dtype(X[c])]
        if text:
            raise ValueError("KNN exige des données numériques : encodez ces colonnes "
                             f"(One-Hot de préférence) : {', '.join(map(str, text))}.")
        missing = [c for c in X.columns if X[c].isna().any()]
        if missing:
            raise ValueError(f"Valeurs manquantes à traiter avant KNN : {', '.join(map(str, missing))}.")
        values = X.to_numpy(dtype=float)
    else:
        values = np.asarray(X, dtype=float)
        if np.isnan(values).any():
            raise ValueError("Des valeurs manquantes sont à traiter avant KNN.")
    if not np.isfinite(values).all():
        raise ValueError("X contient des valeurs infinies.")
    return values


def create_model(params: dict) -> KNNClassifier:
    p = _clean_params(params)
    return KNNClassifier(k=int(p["k"]), metric=p["metric"], p=p["p"], weights=p["weights"])


def train(X_train, y_train, params: dict) -> KNNClassifier:
    """Crée et entraîne le modèle (KNN mémorise le Train)."""
    return create_model(params).fit(check_features(X_train), np.asarray(y_train))


def k_curve(X_train, y_train, params: dict, k_max: int = 50, cv: int = 5, seed: int = 42) -> dict:
    """Accuracy en validation croisée pour k = 1..k_max, sur le Train uniquement.

    Renvoie {"best_k": int, "scores": {k: accuracy}}.
    """
    p = _clean_params(params)
    best_k, scores = find_best_k(check_features(X_train), np.asarray(y_train), k_values=range(1, k_max + 1),
                                 cv=cv, metric=p["metric"], p=p["p"], weights=p["weights"], random_state=seed)
    return {"best_k": best_k, "scores": scores}


def predict_one(model: KNNClassifier, x):
    """Classe prédite et probabilités {classe: probabilité} pour UNE observation prétraitée."""
    x = np.atleast_2d(check_features(x))
    if len(x) != 1:
        raise ValueError("predict_one attend une seule observation.")
    probas = model.predict_proba(x)[0]
    return model.predict(x)[0], dict(zip(model.classes_.tolist(), probas.tolist()))


def neighbors_table(model: KNNClassifier, x, train_raw: pd.DataFrame = None,
                    class_names=None, feature_names=None) -> pd.DataFrame:
    """Les k voisins d'une observation prétraitée x, pour expliquer la prédiction.

    train_raw     : lignes BRUTES du Train, dans le même ordre que celles passées à train()
                    (affichage lisible). Sans elles, les valeurs prétraitées sont affichées.
    class_names   : noms des classes si y était encodé en entiers 0..n-1.
    feature_names : noms des colonnes si train_raw n'est pas fourni.
    """
    idx, dist = model.kneighbors(check_features(x))
    if train_raw is not None:
        if len(train_raw) != len(model.X_train_):
            raise ValueError(f"train_raw a {len(train_raw)} lignes, le Train du modèle en a {len(model.X_train_)}.")
        table = train_raw.iloc[idx].reset_index(drop=True)
    else:
        names = list(feature_names) if feature_names is not None else [f"x{i}" for i in range(model.n_features_)]
        table = pd.DataFrame(model.X_train_[idx], columns=names)
    labels = model.y_train_[idx]
    if class_names is not None:
        labels = np.asarray(class_names)[labels.astype(int)]
    table.insert(0, "Rang", np.arange(1, len(idx) + 1))
    table["Classe"] = labels
    table["Distance"] = dist
    table["Poids du vote"] = model.neighbor_weights(dist)
    return table
