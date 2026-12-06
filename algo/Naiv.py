"""
Algorithme Naïve Bayes (CategoricalNB + GaussianNB).

Les données doivent venir de `src.preprocessing.prepare_train_test` : elles sont
déjà séparées en Train/Test et prétraitées SANS fuite de données (paramètres
appris sur le Train uniquement). Ce fichier ne fait que l'apprentissage,
l'évaluation et la prédiction. Aucune fonction n'affiche quoi que ce soit :
elles renvoient des tableaux / dictionnaires / figures matplotlib que
l'interface affiche (st.dataframe, st.metric, st.pyplot).

Utilisation 1 : à partir de PreparedData (recommandé)
    from algo.Naiv import naive_bayes_depuis_data, predire
    data = pp.prepare_train_test(df, target="risk", preprocessor=prep)
    res = naive_bayes_depuis_data(data)
    res["meilleur"]                                  # 'CategoricalNB' ou 'GaussianNB'
    res["gaussian"]["metriques"]                     # accuracy / precision / recall / f1
    st.pyplot(res["gaussian"]["figures"]["confusion"])
    classe, probas = predire(res["gaussian"]["modele"], data, {"age": 60, ...})

Utilisation 2 : données déjà séparées
    res = naive_bayes(X_train, X_test, y_train, y_test, class_names=data.class_names)

Utilisation 3 : base BRUTE (non prétraitée) + nom de la cible
    res = naive_bayes_depuis_base("data/sample_dirty.csv", cible="risk")

En ligne de commande (depuis le dossier ihm-datamining) :
    python -m algo.Naiv data/sample_dirty.csv risk
"""

from __future__ import annotations

import sys
import warnings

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
from sklearn.naive_bayes import CategoricalNB, GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import KBinsDiscretizer, label_binarize

N_BINS = 5          # CategoricalNB : chaque attribut est découpé en catégories 0 à 4
CRITERE = "f1"      # critère pour choisir le meilleur modèle (robuste au déséquilibre des classes)

NOMS_METRIQUES = {
    "accuracy": "Exactitude (Accuracy)",
    "precision": "Précision (Precision)",
    "recall": "Rappel (Recall)",
    "f1": "F1-Score",
}


# ---------------------------------------------------------------------------
# Construction des modèles
# ---------------------------------------------------------------------------
def construire_modele(variante: str):
    """
    'categorical' : discrétisation en N_BINS intervalles + CategoricalNB.
                    Le discrétiseur fait partie du modèle (Pipeline), donc il
                    est appris sur le Train et réutilisé tel quel sur le Test
                    et sur les nouvelles données à prédire.
    'gaussian'    : GaussianNB sur les attributs numériques.
    """
    if variante == "categorical":
        return make_pipeline(
            KBinsDiscretizer(n_bins=N_BINS, encode="ordinal", strategy="quantile"),
            # min_categories évite une erreur si une catégorie n'apparaît pas dans le Train
            CategoricalNB(min_categories=N_BINS),
        )
    if variante == "gaussian":
        return make_pipeline(GaussianNB())
    raise ValueError(f"Variante inconnue '{variante}' (attendu : 'categorical' ou 'gaussian')")


def entrainer(variante: str, X_train, y_train):
    modele = construire_modele(variante)
    with warnings.catch_warnings():
        # colonnes binaires / peu de valeurs -> moins de N_BINS intervalles : normal
        warnings.simplefilter("ignore")
        modele.fit(X_train, y_train)
    return modele


# ---------------------------------------------------------------------------
# Évaluation (renvoie tout, n'affiche rien)
# ---------------------------------------------------------------------------
def _noms_classes(classes, class_names=None) -> list[str]:
    """Classes encodées (0, 1, 2) -> noms d'origine ('high', 'low', ...)."""
    if class_names is None:
        return [str(c) for c in classes]
    return [str(class_names[int(c)]) for c in classes]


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


def evaluer(nom: str, modele, X_test, y_test, class_names=None, figures: bool = True) -> dict:
    """Mesures, matrice de confusion, rapport par classe, courbes ROC (+ figures)."""
    classes = modele.classes_
    noms = _noms_classes(classes, class_names)
    y_pred = modele.predict(X_test)
    y_score = modele.predict_proba(X_test)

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
        res["figures"] = {
            "metriques": figure_metriques(metriques, f"Mesures de performance Naïve Bayes ({nom})"),
            "confusion": figure_confusion(cm, noms, f"Matrice de confusion Naïve Bayes ({nom})"),
            "roc": figure_roc(roc, f"Courbes ROC - {nom}"),
        }
    return res


# ---------------------------------------------------------------------------
# Les deux variantes + comparaison
# ---------------------------------------------------------------------------
def naive_bayes_categoriel(X_train, X_test, y_train, y_test, class_names=None, figures=True):
    modele = entrainer("categorical", X_train, y_train)
    return evaluer("CategoricalNB", modele, X_test, y_test, class_names, figures)


def naive_bayes_gaussien(X_train, X_test, y_train, y_test, class_names=None, figures=True):
    modele = entrainer("gaussian", X_train, y_train)
    return evaluer("GaussianNB", modele, X_test, y_test, class_names, figures)


def naive_bayes(X_train, X_test, y_train, y_test, class_names=None, figures=True) -> dict:
    """
    Entraîne et évalue les deux variantes. Le meilleur modèle est choisi sur le
    F1-score pondéré : l'accuracy seule est trompeuse quand les classes sont
    déséquilibrées (un modèle qui ignore une classe rare peut avoir une bonne accuracy).
    """
    res_cnb = naive_bayes_categoriel(X_train, X_test, y_train, y_test, class_names, figures)
    res_gnb = naive_bayes_gaussien(X_train, X_test, y_train, y_test, class_names, figures)
    meilleur = ("CategoricalNB"
                if res_cnb["metriques"][CRITERE] >= res_gnb["metriques"][CRITERE]
                else "GaussianNB")
    comparaison = pd.DataFrame(
        {"CategoricalNB": res_cnb["metriques"], "GaussianNB": res_gnb["metriques"]}
    ).T.round(4)
    return {"categorical": res_cnb, "gaussian": res_gnb,
            "comparaison": comparaison, "meilleur": meilleur, "critere": CRITERE}


def naive_bayes_depuis_data(data, figures=True) -> dict:
    """`data` = PreparedData renvoyé par src.preprocessing.prepare_train_test."""
    return naive_bayes(data.X_train, data.X_test, data.y_train, data.y_test,
                       class_names=data.class_names, figures=figures)


def naive_bayes_depuis_base(base, cible, preprocessor=None, test_size=0.2,
                            random_state=42, figures=True):
    """
    base : DataFrame ou chemin (CSV / Excel / ARFF) NON prétraité.
    Le découpage Train/Test est fait AVANT le prétraitement (pas de fuite de données).
    Renvoie (resultats, data).
    """
    from src import preprocessing as pp
    from src.data_loader import load_data

    df = load_data(base) if not isinstance(base, pd.DataFrame) else base
    data = pp.prepare_train_test(df, target=cible, preprocessor=preprocessor,
                                 test_size=test_size, random_state=random_state)
    return naive_bayes_depuis_data(data, figures), data


# ---------------------------------------------------------------------------
# Prédiction d'une nouvelle observation (points 30-32)
# ---------------------------------------------------------------------------
def predire(modele, data, ligne):
    """
    ligne : dict (ou liste de dicts / DataFrame) avec les attributs BRUTS.
    Applique le même prétraitement que le Train (data.transform_new), puis le
    modèle (le discrétiseur de CategoricalNB est inclus dans le modèle).
    Renvoie (classe(s) prédite(s), tableau des probabilités par classe).
    """
    x = data.transform_new(ligne)
    y_pred = modele.predict(x)
    probas = pd.DataFrame(modele.predict_proba(x),
                          columns=_noms_classes(modele.classes_, data.class_names)).round(4)
    classes = data.decode(y_pred)
    return (classes[0] if len(classes) == 1 else classes), probas


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")   # accents corrects sous Windows
    if len(sys.argv) < 3:
        print(__doc__)
        sys.exit(1)
    resultats, _ = naive_bayes_depuis_base(sys.argv[1], sys.argv[2], figures=False)
    for cle in ("categorical", "gaussian"):
        r = resultats[cle]
        print(f"\n===== {r['nom']} =====")
        print(r["rapport_texte"])
        print("Matrice de confusion (lignes = réel, colonnes = prédit) :")
        print(r["matrice_confusion"])
    print("\nComparaison :")
    print(resultats["comparaison"])
    print(f"\nMeilleur modèle ({resultats['critere']}) : {resultats['meilleur']}")
