import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

def train(X_train, y_train, criterion="entropy", max_depth=None):
    """Entraîne un arbre de décision.
    criterion : "entropy" pour C4.5, "gini" pour CART
    max_depth : profondeur maximale (None = pas de limite)
    """
    modele = DecisionTreeClassifier(
        criterion=criterion,
        max_depth=max_depth,
        random_state=42
    )
    modele.fit(X_train, y_train)
    return modele


def predict(modele, X):
    """Renvoie la classe prédite pour chaque ligne de X."""
    return modele.predict(X)


def metrics_by_depth(X_train, y_train, X_test, y_test, criterion="entropy"):
    """Entraîne un arbre pour chaque profondeur (de 1 à la profondeur maximale)
    et renvoie une liste de dictionnaires, un par profondeur."""
    profondeur_max = train(X_train, y_train, criterion).get_depth()

    resultats = []
    for profondeur in range(1, profondeur_max + 1):
        modele = train(X_train, y_train, criterion, profondeur)
        y_pred = modele.predict(X_test)
        resultats.append({
            "profondeur": profondeur,
            "accuracy_train": accuracy_score(y_train, modele.predict(X_train)),
            "accuracy": accuracy_score(y_test, y_pred),
            "precision": precision_score(y_test, y_pred, average="weighted", zero_division=0),
            "recall": recall_score(y_test, y_pred, average="weighted", zero_division=0),
            "f1": f1_score(y_test, y_pred, average="weighted", zero_division=0),
        })
    return resultats


# [Ajout] Dessin de l'arbre (outil demandé dans le TP-3), renvoyé à l'IHM sous forme de figure
def plot_arbre(modele, noms_attributs, noms_classes):
    """Renvoie la figure matplotlib de l'arbre entraîné."""
    fig, ax = plt.subplots(figsize=(20, 10))
    plot_tree(
        modele,
        feature_names=list(noms_attributs),
        class_names=[str(c) for c in noms_classes],
        filled=True,
        rounded=True,
        fontsize=8,
        ax=ax
    )
    ax.set_title(f"Arbre de décision - profondeur {modele.get_depth()}")
    return fig


def meilleure_profondeur(resultats):
    """Profondeur qui donne la meilleure exactitude sur le Test (la plus petite en cas d'égalité)."""
    meilleure = max(resultats, key=lambda r: r["accuracy"])
    return meilleure["profondeur"]



def seuils_originaux(modele, colonnes, preprocessor):
    """Tableau des seuils de l'arbre, avec leur valeur dans l'unité d'origine."""
    import numpy as np
    import pandas as pd
    arbre = modele.tree_
    scaler = getattr(preprocessor, "scaler_", None)
    cols_norm = list(getattr(preprocessor, "scaled_cols_", None) or [])
    lignes = []
    for noeud in range(arbre.node_count):
        if arbre.children_left[noeud] == -1:      # feuille : pas de question
            continue
        attribut = colonnes[arbre.feature[noeud]]
        seuil = arbre.threshold[noeud]
        origine = seuil
        if scaler is not None and attribut in cols_norm:
            vecteur = np.zeros((1, len(cols_norm)))
            vecteur[0, cols_norm.index(attribut)] = seuil
            origine = scaler.inverse_transform(vecteur)[0, cols_norm.index(attribut)]
        decimales = 0 if abs(origine) >= 100 else 2      # grands nombres : pas de virgule
        texte = f"{origine:,.{decimales}f}".replace(",", " ")
        if "." in texte:
            texte = texte.rstrip("0").rstrip(".")
        lignes.append({"nœud": noeud, "question": f"{attribut} <= {seuil:.3f}",
                       "seuil d'origine": f"{attribut} <= {texte}"})
    return pd.DataFrame(lignes)
