"""Branchement du KNN sur le reste du projet. Aucune dépendance à une interface.

Le KNN reçoit les données de `src.preprocessing.prepare_train_test` (PreparedData) :
Train/Test séparés AVANT le prétraitement, paramètres appris sur le Train seulement.
Il est évalué par `src.evaluation.evaluer`, comme Naïve Bayes, C4.5 et CART :
les résultats ont la même forme et se comparent directement.

    from algo.knn.backend import projet as knn
    data = pp.prepare_train_test(df, "risk", pp.Preprocessor(scaling="minmax"))
    knn.avertissements(data)                             # problèmes de mise à l'échelle
    courbe = knn.k_curve_depuis_data(data, params)         # choix de k sur le Train
    fig = knn.figure_k_curve(courbe["scores"], courbe["best_k"])
    res = knn.knn_depuis_data(data, {"k": courbe["best_k"]})
    res["metriques"], res["matrice_confusion"], res["figures"]["roc"]
    classe, probas = knn.predire(res["modele"], data, {"age": 60, "sex": "male", ...})
    table = knn.voisins(res["modele"], data, {"age": 60, ...})
"""
from __future__ import annotations

from src.evaluation import evaluer, tableau_probas

from .service import _clean_params, k_curve, neighbors_table, train


def avertissements(data) -> list[str]:
    """
    KNN compare des distances : tous les attributs doivent être à la même échelle.
    Renvoie les problèmes de prétraitement à signaler (liste vide si tout va bien).
    """
    prep = data.preprocessor
    msgs = []
    if prep.scaling == "none":
        msgs.append("KNN repose sur des distances : sans normalisation, les attributs à grande "
                    "échelle (ex. un revenu) écrasent les autres. Choisissez une normalisation "
                    "Min-Max ou une standardisation (Z-score) dans le prétraitement.")
        return msgs
    entiers = [c for c, s in prep.encoding_spec_.items()
               if s["method"] in ("label", "ordinal") and len(s["categories"]) > 2
               and c not in prep.scaled_cols_]
    if entiers:
        msgs.append("Ces attributs sont encodés en entiers 0..n-1 mais ne sont pas mis à l'échelle : "
                    f"{', '.join(entiers)}. Ils pèsent plus que les autres dans la distance ; "
                    "préférez l'encodage One-Hot pour KNN.")
    return msgs


def entrainer_depuis_data(data, params: dict | None = None):
    """Entraîne le KNN sur le Train prétraité."""
    return train(data.X_train, data.y_train, params or {})


def k_curve_depuis_data(data, params: dict | None = None, k_max: int = 50, cv: int = 5, seed: int = 42) -> dict:
    """Accuracy en validation croisée pour k = 1..k_max, sur le Train uniquement (pas de fuite)."""
    return k_curve(data.X_train, data.y_train, params or {}, k_max=k_max, cv=cv, seed=seed)


def figure_k_curve(scores: dict, best_k: int, current_k: int | None = None):
    """Courbe accuracy (validation croisée) selon k. Renvoie une figure matplotlib."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ks, accs = list(scores), list(scores.values())
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    ax.plot(ks, accs, linewidth=2.2, marker="o", markersize=3.5)
    ax.scatter([best_k], [scores[best_k]], s=110, color="#FFB000", edgecolor="#0D1B2A", zorder=3,
               label=f"Meilleur k = {best_k}")
    if current_k in scores and current_k != best_k:
        ax.axvline(current_k, color="#64748B", linestyle="--", linewidth=1.2, label=f"k choisi = {current_k}")
    ax.set_xlabel("k (nombre de voisins)")
    ax.set_ylabel("Accuracy (validation croisée)")
    ax.grid(alpha=0.3)
    ax.legend(frameon=False, loc="lower left")
    fig.tight_layout()
    plt.close(fig)
    return fig


def knn_depuis_data(data, params: dict | None = None, figures: bool = True) -> dict:
    """
    Entraîne puis évalue le KNN sur le Test. Même résultat que les autres algorithmes
    (src.evaluation.evaluer), plus "params" et "avertissements".
    """
    modele = entrainer_depuis_data(data, params)
    p = _clean_params(params)
    nom = f"KNN (k={p['k']})"
    res = evaluer(nom, modele, data.X_test, data.y_test, data.class_names, figures, "KNN")
    res["params"] = p
    res["avertissements"] = avertissements(data)
    return res


def predire(modele, data, ligne):
    """
    ligne : dict (ou liste de dicts / DataFrame) avec les attributs BRUTS, tels que
    l'utilisateur les saisit. Même prétraitement que le Train (data.transform_new).
    Renvoie (classe(s) prédite(s) avec leur nom d'origine, probabilités par classe).
    """
    x = data.transform_new(ligne)
    classes = data.decode(modele.predict(x))
    return (classes[0] if len(classes) == 1 else classes), tableau_probas(modele, x, data.class_names)


def voisins(modele, data, ligne):
    """Les k voisins d'UNE nouvelle observation brute : valeurs brutes du Train, classe, distance, poids."""
    x = data.transform_new(ligne)
    if len(x) != 1:
        raise ValueError("voisins attend une seule observation.")
    return neighbors_table(modele, x, train_raw=data.X_train_raw, class_names=data.class_names)
