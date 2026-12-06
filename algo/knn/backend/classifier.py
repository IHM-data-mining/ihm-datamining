"""Backend KNN : l'algorithme K plus proches voisins, implémenté avec NumPy.

Aucune dépendance à une interface.
    KNNClassifier : fit / predict / predict_proba / kneighbors, comme les autres modèles
        distances   : euclidienne, manhattan, minkowski (p)
        pondération : uniforme ou 1 / distance
        égalités    : somme des distances la plus faible, puis classe du voisin le plus proche
    find_best_k   : choix de K par validation croisée, sur le TRAIN uniquement (pas de fuite)
"""
import math

import numpy as np

METRICS = ("euclidean", "manhattan", "minkowski")
WEIGHTS = ("uniform", "distance")


class KNNClassifier:
    def __init__(self, k=5, metric="euclidean", p=2, weights="uniform"):
        if not isinstance(k, (int, np.integer)) or isinstance(k, bool) or k < 1:
            raise ValueError(f"k doit être un entier ≥ 1 (reçu : {k!r})")
        if metric not in METRICS:
            raise ValueError(f"La distance doit être parmi {METRICS} (reçu : {metric!r})")
        if metric == "minkowski" and p < 1:
            raise ValueError(f"p doit être ≥ 1 pour la distance de Minkowski (reçu : {p!r})")
        if weights not in WEIGHTS:
            raise ValueError(f"La pondération doit être parmi {WEIGHTS} (reçu : {weights!r})")
        self.k = int(k)
        self.metric = metric
        self.p = p
        self.weights = weights

    # ------------------------------------------------------------------ apprentissage
    def fit(self, X, y):
        """KNN est paresseux : « apprendre » revient à mémoriser le Train."""
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        if X.ndim != 2:
            raise ValueError("X doit être un tableau 2D (observations × attributs)")
        if len(X) != len(y):
            raise ValueError(f"X ({len(X)} lignes) et y ({len(y)} valeurs) n'ont pas la même taille")
        if np.isnan(X).any():
            raise ValueError("X contient des valeurs manquantes : traitez-les avant KNN")
        if self.k > len(X):
            raise ValueError(f"k ({self.k}) ne peut pas dépasser la taille du Train ({len(X)})")
        self.X_train_ = X
        self.y_train_ = y
        self.classes_ = np.unique(y)
        self.n_features_ = X.shape[1]
        return self

    # ------------------------------------------------------------------ voisins
    def _check_X(self, X):
        if not hasattr(self, "X_train_"):
            raise RuntimeError("Le modèle KNN n'est pas entraîné : appelez fit() d'abord")
        X = np.atleast_2d(np.asarray(X, dtype=float))
        if X.shape[1] != self.n_features_:
            raise ValueError(f"X a {X.shape[1]} attributs alors que le modèle en attend {self.n_features_}")
        if np.isnan(X).any():
            raise ValueError("X contient des valeurs manquantes")
        return X

    def _distances(self, x):
        """Distance entre une observation x et toutes les observations du Train."""
        diff = np.abs(self.X_train_ - x)
        if self.metric == "manhattan":
            return diff.sum(axis=1)
        if self.metric == "minkowski":
            return (diff ** self.p).sum(axis=1) ** (1 / self.p)
        return np.sqrt((diff ** 2).sum(axis=1))

    def _sorted_neighbors(self, x, k):
        d = self._distances(x)
        idx = np.argsort(d, kind="stable")[:k]
        return idx, d[idx]

    def kneighbors(self, x):
        """Indices (lignes du Train) et distances des k voisins de x, du plus proche au plus loin."""
        x = self._check_X(x)[0]
        return self._sorted_neighbors(x, self.k)

    def neighbor_weights(self, dist):
        """Poids du vote de chaque voisin."""
        dist = np.asarray(dist, dtype=float)
        if self.weights == "uniform":
            return np.ones(len(dist))
        if np.any(dist == 0):  # point identique : seuls les voisins à distance 0 votent
            return (dist == 0).astype(float)
        return 1.0 / dist

    def _scores(self, labels, dist):
        w = self.neighbor_weights(dist)
        return np.array([w[labels == c].sum() for c in self.classes_])

    def _decide(self, labels, dist):
        """Classe gagnante à partir des voisins triés (classes et distances)."""
        scores = self._scores(labels, dist)
        tied = np.flatnonzero(np.isclose(scores, scores.max()))
        if len(tied) > 1:  # égalité 1 : voisins les plus proches au total
            sums = np.array([dist[labels == self.classes_[c]].sum() for c in tied])
            tied = tied[np.isclose(sums, sums.min())]
        if len(tied) > 1:  # égalité 2 : classe du voisin le plus proche
            tied_classes = self.classes_[tied]
            return next(label for label in labels if label in tied_classes)
        return self.classes_[tied[0]]

    # ------------------------------------------------------------------ prédiction
    def predict(self, X):
        X = self._check_X(X)
        out = []
        for x in X:
            idx, dist = self._sorted_neighbors(x, self.k)
            out.append(self._decide(self.y_train_[idx], dist))
        return np.array(out, dtype=self.classes_.dtype)

    def predict_proba(self, X):
        X = self._check_X(X)
        proba = np.empty((len(X), len(self.classes_)))
        for row, x in enumerate(X):
            idx, dist = self._sorted_neighbors(x, self.k)
            scores = self._scores(self.y_train_[idx], dist)
            proba[row] = scores / scores.sum()
        return proba

    def get_params(self):
        return {"k": self.k, "metric": self.metric, "p": self.p, "weights": self.weights}

    def __repr__(self):
        return "KNNClassifier(" + ", ".join(f"{k}={v!r}" for k, v in self.get_params().items()) + ")"


def find_best_k(X, y, k_values=None, cv=5, metric="euclidean", p=2, weights="uniform", random_state=42):
    """Accuracy moyenne de chaque K en validation croisée stratifiée, sur le Train uniquement.

    Renvoie (meilleur_k, {k: accuracy}). En cas d'égalité, le plus petit K est retenu.
    Les distances ne sont calculées qu'une fois par point : tester 50 valeurs de K
    coûte à peine plus cher qu'en tester une.
    """
    from sklearn.model_selection import StratifiedKFold

    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    n_splits = min(cv, np.unique(y, return_counts=True)[1].min())
    if n_splits < 2:
        raise ValueError("Chaque classe doit avoir au moins 2 observations pour la validation croisée.")
    folds = list(StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state).split(X, y))

    smallest_train = min(len(train) for train, _ in folds)
    if k_values is None:
        k_values = range(1, max(1, math.isqrt(len(X))) + 1)
    k_values = sorted(k for k in set(k_values) if 1 <= k <= smallest_train)
    if not k_values:
        raise ValueError("Aucune valeur de K n'est compatible avec la taille des folds.")
    k_max = k_values[-1]

    correct = {k: 0 for k in k_values}
    for train, val in folds:
        model = KNNClassifier(k=k_max, metric=metric, p=p, weights=weights).fit(X[train], y[train])
        for x, truth in zip(X[val], y[val]):
            idx, dist = model._sorted_neighbors(x, k_max)
            labels = model.y_train_[idx]
            for k in k_values:
                correct[k] += model._decide(labels[:k], dist[:k]) == truth
    # Chaque observation est validée une seule fois : accuracy globale de la validation croisée
    scores = {k: correct[k] / len(y) for k in k_values}
    best_k = max(scores, key=lambda k: (scores[k], -k))
    return best_k, scores
