"""
Évaluation commune à tous les algorithmes (PDF, points 24 à 29).

Tous les modèles (Naïve Bayes, KNN, C4.5, CART) sont évalués par la même
fonction `evaluer`, pour que leurs résultats soient comparables et aient la
même forme dans l'interface. Rien n'est affiché ici : tout est renvoyé
(DataFrame, dict, figures matplotlib).

Le modèle doit avoir `classes_`, `predict(X)` et `predict_proba(X)`.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # pas de fenêtre : les figures sont renvoyées à l'interface
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    auc,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_curve,
)
from sklearn.preprocessing import label_binarize

CRITERE = "f1"      # critère de comparaison : robuste au déséquilibre des classes

NOMS_METRIQUES = {
    "accuracy": "Exactitude (Accuracy)",
    "precision": "Précision (Precision)",
    "recall": "Rappel (Recall)",
    "f1": "F1-Score",
}


def noms_classes(classes, class_names=None) -> list[str]:
    """Classes encodées (0, 1, 2) -> noms d'origine ('high', 'low', ...)."""
    if class_names is None:
        return [str(c) for c in classes]
    return [str(class_names[int(c)]) for c in classes]


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def figure_metriques(metriques: dict, titre: str):
    """Tableau Accuracy / Precision / Recall / F1 coloré en bleu."""
    lignes = [[NOMS_METRIQUES[k], round(v, 4)] for k, v in metriques.items()]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.axis("off")
    table = ax.table(cellText=lignes, colLabels=["Mesure", "Valeur"], loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(12)
    table.auto_set_column_width(col=[0, 1])
    table.scale(1.5, 2.5)
    for i, color in enumerate(["#ADD8E6", "#7AC9F1", "#4BB4FF", "#1E90FF"]):
        for j in range(2):
            table[(i + 1, j)].set_facecolor(color)
    ax.set_title(titre, fontsize=14, pad=20)
    plt.close(fig)
    return fig


def figure_confusion(cm, noms, titre: str):
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=noms).plot(cmap="Blues", ax=ax)
    ax.set_title(titre, fontsize=14)
    fig.tight_layout()
    plt.close(fig)
    return fig


def figure_roc(roc: dict, titre: str):
    fig, ax = plt.subplots(figsize=(8, 6))
    for classe, c in roc.items():
        ax.plot(c["fpr"], c["tpr"], label=f"{classe} (AUC = {c['auc']:.2f})")
    ax.plot([0, 1], [0, 1], "k--", label="Hasard")
    ax.set_xlabel("Taux de faux positifs (FPR)")
    ax.set_ylabel("Taux de vrais positifs (TPR)")
    ax.set_title(titre)
    ax.legend(loc="lower right")
    ax.grid(True)
    fig.tight_layout()
    plt.close(fig)
    return fig


def figure_comparaison(comparaison: pd.DataFrame, titre: str = "Comparaison des algorithmes"):
    """Barres groupées : une couleur par mesure, un groupe par modèle (point 29)."""
    fig, ax = plt.subplots(figsize=(max(6, 1.8 * len(comparaison)), 4.5))
    comparaison.plot(kind="bar", ax=ax, rot=0, ylim=(0, 1.05))
    ax.set_ylabel("Score")
    ax.set_title(titre)
    ax.legend(loc="lower right")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    plt.close(fig)
    return fig


# ---------------------------------------------------------------------------
# Évaluation
# ---------------------------------------------------------------------------
def evaluer(nom: str, modele, X_test, y_test, class_names=None, figures: bool = True,
            algorithme: str = "") -> dict:
    """
    Mesures (pondérées par classe), matrice de confusion, rapport par classe,
    courbes ROC un-contre-tous (+ figures).

    nom        : nom du modèle ('GaussianNB', 'KNN (k=5)'...)
    algorithme : préfixe des titres des figures ('Naïve Bayes', 'KNN'...)
    """
    classes = modele.classes_
    noms = noms_classes(classes, class_names)
    y_test = np.asarray(y_test)
    y_pred = np.asarray(modele.predict(X_test))
    y_score = np.asarray(modele.predict_proba(X_test))

    metriques = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, average="weighted", zero_division=0),
        "recall": recall_score(y_test, y_pred, average="weighted", zero_division=0),
        "f1": f1_score(y_test, y_pred, average="weighted", zero_division=0),
    }
    cm = confusion_matrix(y_test, y_pred, labels=classes)
    rapport_dict = classification_report(y_test, y_pred, labels=classes, target_names=noms,
                                         zero_division=0, output_dict=True)
    rapport_texte = classification_report(y_test, y_pred, labels=classes, target_names=noms,
                                          zero_division=0)

    # Courbes ROC (un-contre-tous), en binaire et en multiclasse
    y_bin = label_binarize(y_test, classes=classes)
    if len(classes) == 2:
        y_bin = np.hstack([1 - y_bin, y_bin])
    roc = {}
    for i, classe in enumerate(noms):
        if len(np.unique(y_bin[:, i])) == 2:
            fpr, tpr, _ = roc_curve(y_bin[:, i], y_score[:, i])
            roc[classe] = {"fpr": fpr.tolist(), "tpr": tpr.tolist(), "auc": float(auc(fpr, tpr))}

    res = {
        "nom": nom,
        "modele": modele,
        "metriques": metriques,
        "matrice_confusion": pd.DataFrame(cm, index=noms, columns=noms),   # lignes = réel, colonnes = prédit
        "rapport": pd.DataFrame(rapport_dict).T,
        "rapport_texte": rapport_texte,
        "roc": roc,
        "y_pred": y_pred,
        "figures": {},
    }
    if figures:
        titre = f"{algorithme} ({nom})" if algorithme and algorithme not in nom else nom
        res["figures"] = {
            "metriques": figure_metriques(metriques, f"Mesures de performance {titre}"),
            "confusion": figure_confusion(cm, noms, f"Matrice de confusion {titre}"),
            "roc": figure_roc(roc, f"Courbes ROC - {titre}"),
        }
    return res


def comparer(resultats: list[dict], critere: str = CRITERE, figure: bool = True) -> dict:
    """
    Compare plusieurs résultats de `evaluer` (point 29).
    Renvoie {"tableau": DataFrame modèles x mesures, "meilleur": nom, "critere", "figure"}.
    """
    tableau = pd.DataFrame({r["nom"]: r["metriques"] for r in resultats}).T.round(4)
    meilleur = tableau[critere].idxmax()        # en cas d'égalité : le premier de la liste
    out = {"tableau": tableau, "meilleur": meilleur, "critere": critere}
    if figure:
        out["figure"] = figure_comparaison(tableau)
    return out


def tableau_probas(modele, X, class_names=None) -> pd.DataFrame:
    """Probabilités par classe (colonnes = noms d'origine) pour une ou plusieurs lignes."""
    return pd.DataFrame(modele.predict_proba(X),
                        columns=noms_classes(modele.classes_, class_names)).round(4)
