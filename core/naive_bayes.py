"""
Algorithme Naïve Bayes (CategoricalNB + GaussianNB).

Les données doivent venir de `src.preprocessing.prepare_train_test` : elles sont
déjà séparées en Train/Test et prétraitées SANS fuite de données (paramètres
appris sur le Train uniquement). Ce fichier ne fait que l'apprentissage et la
prédiction ; l'évaluation est commune à tous les algorithmes (src/evaluation.py).
Aucune fonction n'affiche quoi que ce soit : elles renvoient des tableaux /
dictionnaires / figures matplotlib.

Utilisation 1 : à partir de PreparedData (recommandé)
    from algo.naivep.Naiv import naive_bayes_depuis_data, predire
    data = pp.prepare_train_test(df, target="risk", preprocessor=prep)
    res = naive_bayes_depuis_data(data)
    res["meilleur"]                                  # 'CategoricalNB' ou 'GaussianNB'
    res["gaussian"]["metriques"]                     # accuracy / precision / recall / f1
    fig = res["gaussian"]["figures"]["confusion"]    # figure matplotlib
    classe, probas = predire(res["gaussian"]["modele"], data, {"age": 60, ...})

Utilisation 2 : données déjà séparées
    res = naive_bayes(X_train, X_test, y_train, y_test, class_names=data.class_names)

Utilisation 3 : base BRUTE (non prétraitée) + nom de la cible
    res, data = naive_bayes_depuis_base("data/sample_dirty.csv", cible="risk")

En ligne de commande (depuis le dossier ihm-datamining) :
    python -m algo.naivep.Naiv data/sample_dirty.csv risk
"""

from __future__ import annotations

import sys
import warnings

import pandas as pd
from sklearn.naive_bayes import CategoricalNB, GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import KBinsDiscretizer

from .evaluation import CRITERE, comparer, evaluer, tableau_probas
from sklearn.compose import ColumnTransformer

N_BINS = 5          # CategoricalNB : chaque attribut est découpé en catégories 0 à 4


# ---------------------------------------------------------------------------
# Construction des modèles
# ---------------------------------------------------------------------------
def colonnes_par_type(X):
    """Comme au TP-2 : catégorielles = colonnes 0/1 (attributs encodés One-Hot), numériques = les autres."""
    categorielles = [c for c in X.columns if set(pd.unique(X[c])) <= {0, 1}]
    numeriques = [c for c in X.columns if c not in categorielles]
    return categorielles, numeriques


def selection(colonnes):
    """Étape du Pipeline qui garde seulement les colonnes choisies."""
    return ColumnTransformer([("selection", "passthrough", colonnes)], remainder="drop")


def construire_modele(variante: str, X_train):
    categorielles, numeriques = colonnes_par_type(X_train)
    if variante == "categorical":
        if categorielles:
            # Méthode du TP-2 : CategoricalNB sur les attributs catégoriels seulement
            return make_pipeline(selection(categorielles), CategoricalNB(min_categories=2))
        # Aucun attribut catégoriel (ex. iris) : on discrétise les numériques (Han, chap. 2)
        return make_pipeline(
            KBinsDiscretizer(n_bins=N_BINS, encode="ordinal", strategy="quantile"),
            CategoricalNB(min_categories=N_BINS),
        )
    if variante == "gaussian":
        # Méthode du TP-2 : GaussianNB sur les attributs numériques seulement
        return make_pipeline(selection(numeriques or list(X_train.columns)), GaussianNB())
    raise ValueError(f"Variante inconnue '{variante}' (attendu : 'categorical' ou 'gaussian')")


def entrainer(variante: str, X_train, y_train):
    modele = construire_modele(variante, X_train)
    with warnings.catch_warnings():
        # colonnes binaires / peu de valeurs -> moins de N_BINS intervalles : normal
        warnings.simplefilter("ignore")
        modele.fit(X_train, y_train)
    return modele


# ---------------------------------------------------------------------------
# Les deux variantes + comparaison
# ---------------------------------------------------------------------------
def naive_bayes_categoriel(X_train, X_test, y_train, y_test, class_names=None, figures=True):
    modele = entrainer("categorical", X_train, y_train)
    return evaluer("CategoricalNB", modele, X_test, y_test, class_names, figures, "Naïve Bayes")


def naive_bayes_gaussien(X_train, X_test, y_train, y_test, class_names=None, figures=True):
    modele = entrainer("gaussian", X_train, y_train)
    return evaluer("GaussianNB", modele, X_test, y_test, class_names, figures, "Naïve Bayes")


def naive_bayes(X_train, X_test, y_train, y_test, class_names=None, figures=True) -> dict:
    """
    Entraîne et évalue les deux variantes. Le meilleur modèle est choisi sur le
    F1-score pondéré : l'accuracy seule est trompeuse quand les classes sont
    déséquilibrées (un modèle qui ignore une classe rare peut avoir une bonne accuracy).
    """
    res_cnb = naive_bayes_categoriel(X_train, X_test, y_train, y_test, class_names, figures)
    res_gnb = naive_bayes_gaussien(X_train, X_test, y_train, y_test, class_names, figures)
    comp = comparer([res_cnb, res_gnb], CRITERE, figure=False)
    return {"categorical": res_cnb, "gaussian": res_gnb,
            "comparaison": comp["tableau"], "meilleur": comp["meilleur"], "critere": CRITERE}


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
    from . import preprocessing as pp
    from .data_loader import load_data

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
    classes = data.decode(modele.predict(x))
    probas = tableau_probas(modele, x, data.class_names)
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