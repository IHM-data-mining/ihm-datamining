"""Classification et évaluation. Aucune dépendance à Streamlit.

>>> PLACEHOLDERS À BRANCHER :
    create_model(nom, params) : renvoyer un objet avec .fit(X, y) et .predict(X)
    evaluate(...)             : garder les clés du dictionnaire renvoyé
y est toujours encodé en entiers 0..n_classes-1.
"""
import numpy as np
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             precision_recall_fscore_support)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier

from c45 import C45Classifier
from preprocessing import Preprocessor, clean_rows, split_column_types

KNN, NB, C45, CART = "KNN", "Naïve Bayes", "Arbre C4.5", "Arbre CART"
MODEL_NAMES = [KNN, NB, C45, CART]


def create_model(name: str, params: dict):
    if name == KNN:
        return KNeighborsClassifier(**params)
    if name == NB:
        return GaussianNB(**params)
    if name == C45:
        return C45Classifier(**params)
    if name == CART:
        return DecisionTreeClassifier(**params)
    raise ValueError(f"Algorithme inconnu : {name}")


def evaluate(y_true, y_pred, class_names):
    labels = np.arange(len(class_names))
    result = {"accuracy": accuracy_score(y_true, y_pred),
              "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels)}
    for avg in ("macro", "weighted"):
        p, r, f, _ = precision_recall_fscore_support(
            y_true, y_pred, labels=labels, average=avg, zero_division=0)
        result[avg] = {"precision": p, "recall": r, "f1": f}
    result["report"] = classification_report(
        y_true, y_pred, labels=labels, target_names=[str(c) for c in class_names],
        output_dict=True, zero_division=0)
    return result


def train_and_evaluate(df_raw, target, config, name, params,
                       test_size=0.2, seed=42, stratify=True):
    """Chaîne complète : nettoyage -> découpage -> prétraitement appris sur le train -> modèle."""
    df, _ = clean_rows(df_raw, target, config)
    X = df.drop(columns=target)
    if X.shape[1] == 0:
        raise ValueError("Il ne reste aucune colonne explicative.")

    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(df[target].astype(str))
    if len(label_encoder.classes_) < 2:
        raise ValueError("La colonne cible doit contenir au moins 2 classes.")

    warnings = []
    n_classes = len(label_encoder.classes_)
    n_test = int(np.ceil(len(y) * test_size))
    if stratify and (np.bincount(y).min() < 2 or min(n_test, len(y) - n_test) < n_classes):
        stratify = False
        warnings.append("Stratification désactivée : effectifs insuffisants par classe.")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y if stratify else None)

    prep = Preprocessor(config)
    X_train_t, y_train_t = prep.fit_transform(X_train, y_train)
    X_test_t = prep.transform(X_test)

    # Vérifications avec des messages compréhensibles
    if X_train_t.isna().any().any() or X_test_t.isna().any().any():
        raise ValueError("Des valeurs manquantes subsistent. À l'étape 3, choisissez une "
                         "imputation ou la suppression des lignes incomplètes.")
    categorical = split_column_types(X_train_t)[1]
    if categorical and name != C45:
        raise ValueError(f"{name} exige des données numériques. Activez un encodage à "
                         f"l'étape 3 (colonnes : {', '.join(map(str, categorical))}).")
    if len(np.unique(y_train_t)) < 2:
        raise ValueError("Le jeu d'entraînement ne contient qu'une seule classe.")
    if name == KNN and params["n_neighbors"] > len(y_train_t):
        raise ValueError(f"k ne peut pas dépasser {len(y_train_t)} (taille du train).")

    model = create_model(name, params)
    model.fit(X_train_t, y_train_t)
    metrics = evaluate(y_test, model.predict(X_test_t), label_encoder.classes_)
    metrics["train_accuracy"] = accuracy_score(y_train_t, model.predict(X_train_t))

    # Informations nécessaires au formulaire de prédiction (valeurs brutes du train)
    num, _ = split_column_types(X_train)
    schema = {}
    for c in X.columns:
        values = X_train[c].dropna()
        if c in num:
            clean = values[np.isfinite(values.astype(float))]
            schema[c] = {"type": "num",
                         "default": float(clean.median()) if len(clean) else 0.0,
                         "min": float(clean.min()) if len(clean) else 0.0,
                         "max": float(clean.max()) if len(clean) else 0.0}
        else:
            schema[c] = {"type": "cat", "options": sorted(values.astype(str).unique()),
                         "default": str(values.astype(str).mode().iloc[0]) if len(values) else ""}

    return {"name": name, "params": params, "model": model, "preprocessor": prep,
            "label_encoder": label_encoder, "schema": schema,
            "feature_names": list(X_train_t.columns), "metrics": metrics,
            "n_train": len(y_train_t), "n_test": len(y_test),
            "test_size": test_size, "seed": seed, "stratify": stratify,
            "warnings": warnings}


def predict_one(bundle: dict, observation: dict):
    """Prédit une observation BRUTE. Renvoie (classe, {classe: probabilité} ou None)."""
    import pandas as pd
    X = bundle["preprocessor"].transform(pd.DataFrame([observation]))
    model, encoder = bundle["model"], bundle["label_encoder"]
    label = encoder.inverse_transform(model.predict(X).astype(int))[0]
    probas = None
    if hasattr(model, "predict_proba"):
        values = model.predict_proba(X)[0]
        names = encoder.inverse_transform(model.classes_.astype(int))
        probas = dict(zip(names, values))
    return label, probas
