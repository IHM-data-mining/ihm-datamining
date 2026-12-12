import numpy as np
from sklearn.model_selection import cross_val_score
from sklearn.neighbors import KNeighborsClassifier


def courbe_k(X_train, y_train, k_max=20, cv=5):
    """Comme au TP-2 : précision moyenne (validation croisée, 5 plis) sur le Train, pour k = 1 à k_max."""
    k_max = min(k_max, len(X_train) * (cv - 1) // cv)    # k ne peut pas dépasser la taille d'un pli
    k_values = list(range(1, k_max + 1))
    accuracies = []
    for k in k_values:
        knn = KNeighborsClassifier(n_neighbors=k)
        scores = cross_val_score(knn, X_train, y_train, cv=cv, scoring="accuracy")
        accuracies.append(scores.mean())
    meilleur_k = k_values[int(np.nanargmax(accuracies))]
    return k_values, accuracies, meilleur_k


def train(X_train, y_train, k):
    """Crée et entraîne le KNN avec le k choisi."""
    modele = KNeighborsClassifier(n_neighbors=k)
    modele.fit(X_train, y_train)
    return modele