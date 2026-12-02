"""C4.5 pédagogique (scikit-learn ne le fournit pas).

Inclus : ratio de gain, divisions multi-branches (catégoriel), seuils binaires
(numérique) avec pénalité MDL, élagage pessimiste par remplacement de sous-arbre.
Non inclus : instances fractionnaires pour les valeurs manquantes, élévation de
sous-arbre. >>> PLACEHOLDER : remplaçable par l'implémentation du groupe (fit / predict).
"""
import numpy as np
import pandas as pd
from scipy.stats import beta

from preprocessing import split_column_types


def _entropy(counts):
    p = counts[counts > 0] / counts.sum()
    return float(-(p * np.log2(p)).sum())


class C45Classifier:
    def __init__(self, max_depth=None, min_samples_leaf=2, confidence=0.25, prune=True):
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.confidence = confidence
        self.prune = prune

    def fit(self, X: pd.DataFrame, y):
        if X.isna().any().any():
            raise ValueError("C4.5 (version fournie) n'accepte pas les valeurs manquantes.")
        y = np.asarray(y).astype(int)
        self.classes_ = np.unique(y)
        self.n_classes_ = int(y.max()) + 1
        self.feature_names_ = list(X.columns)
        self.numeric_ = set(split_column_types(X)[0])
        self.tree_ = self._build(X.reset_index(drop=True), y, 0, set())
        return self

    # ---------- construction ----------
    def _counts(self, y):
        return np.bincount(y, minlength=self.n_classes_)

    def _candidate(self, x, y, numeric, base):
        """Meilleure division sur un attribut : (gain, ratio, seuil, masques) ou None."""
        n = len(y)
        if numeric:
            order = np.argsort(x, kind="stable")
            xs, ys = x[order], y[order]
            cuts = np.nonzero(xs[1:] != xs[:-1])[0] + 1  # taille de la branche gauche
            n_cuts = len(cuts)
            cuts = cuts[(cuts >= self.min_samples_leaf) & (cuts <= n - self.min_samples_leaf)]
            if len(cuts) == 0:
                return None
            cumul = np.cumsum(np.eye(self.n_classes_)[ys], axis=0)
            gains = [base - (i * _entropy(cumul[i - 1]) +
                             (n - i) * _entropy(cumul[-1] - cumul[i - 1])) / n for i in cuts]
            best = int(np.argmax(gains))
            i = cuts[best]
            threshold = (xs[i - 1] + xs[i]) / 2
            gain = gains[best] - np.log2(n_cuts) / n  # correction MDL
            masks = {"<=": x <= threshold, ">": x > threshold}
        else:
            values = np.unique(x)
            masks = {v: x == v for v in values}
            sizes = np.array([m.sum() for m in masks.values()])
            if len(values) < 2 or (sizes >= self.min_samples_leaf).sum() < 2:
                return None
            threshold = None
            gain = base - sum(m.sum() / n * _entropy(self._counts(y[m])) for m in masks.values())
        sizes = np.array([m.sum() for m in masks.values()])
        if gain <= 1e-12 or (sizes == 0).any():
            return None
        return gain, gain / _entropy(sizes), threshold, masks

    def _build(self, X, y, depth, used):
        counts = self._counts(y)
        node = {"counts": counts, "label": int(counts.argmax()), "feature": None}
        if ((counts > 0).sum() == 1 or len(y) < 2 * self.min_samples_leaf
                or (self.max_depth is not None and depth >= self.max_depth)):
            return node

        base = _entropy(counts)
        candidates = []
        for f in self.feature_names_:
            if f in used:
                continue
            x = X[f].to_numpy() if f in self.numeric_ else X[f].astype(str).to_numpy()
            found = self._candidate(x, y, f in self.numeric_, base)
            if found:
                candidates.append((f, *found))
        if not candidates:
            return node

        # Heuristique de Quinlan : meilleur ratio parmi les gains >= gain moyen
        mean_gain = np.mean([c[1] for c in candidates])
        feature, _, _, threshold, masks = max(
            (c for c in candidates if c[1] >= mean_gain - 1e-12), key=lambda c: c[2])

        # Un attribut catégoriel n'est utilisé qu'une fois par branche
        next_used = used if feature in self.numeric_ else used | {feature}
        node.update(feature=feature, threshold=threshold, children={
            key: self._build(X.loc[m].reset_index(drop=True), y[m], depth + 1, next_used)
            for key, m in masks.items()})

        if self.prune and self._errors(node) >= self._leaf_error(counts) - 1e-9:
            node.update(feature=None, children={})
        return node

    def _leaf_error(self, counts):
        """Nombre d'erreurs estimé (borne supérieure de confiance binomiale)."""
        n = counts.sum()
        e = n - counts.max()
        return n * beta.ppf(1 - self.confidence, e + 1, n - e) if e < n else n

    def _errors(self, node):
        if node["feature"] is None:
            return self._leaf_error(node["counts"])
        return sum(self._errors(child) for child in node["children"].values())

    # ---------- prédiction ----------
    def _predict_row(self, row):
        node = self.tree_
        while node["feature"] is not None:
            f = node["feature"]
            if node["threshold"] is None:
                key = str(row[f])
            else:
                key = "<=" if row[f] <= node["threshold"] else ">"
            if key not in node["children"]:  # catégorie inconnue -> classe majoritaire
                break
            node = node["children"][key]
        return node["label"]

    def predict(self, X: pd.DataFrame):
        return np.array([self._predict_row(row) for row in X.to_dict("records")], dtype=int)

    # ---------- représentations ----------
    def _branches(self, node):
        for key, child in node["children"].items():
            test = f"= {key}" if node["threshold"] is None else f"{key} {node['threshold']:.4g}"
            yield test, child

    def to_text(self, class_names):
        lines = []

        def walk(node, indent):
            if node["feature"] is None:
                lines.append(f"{indent}→ {class_names[node['label']]} (n={node['counts'].sum()})")
                return
            for test, child in self._branches(node):
                lines.append(f"{indent}{node['feature']} {test}")
                walk(child, indent + "|   ")

        walk(self.tree_, "")
        return "\n".join(lines)

    def to_dot(self, class_names, max_depth=4):
        """Code Graphviz, affichable avec st.graphviz_chart."""
        def esc(s):
            return str(s).replace("\\", "\\\\").replace('"', '\\"')

        lines = ["digraph C45 {", 'node [shape=box, style="rounded"];']
        counter = [0]

        def walk(node, depth):
            me = counter[0]
            counter[0] += 1
            if node["feature"] is None:
                label = f"{esc(class_names[node['label']])}\\nn={node['counts'].sum()}"
            elif depth >= max_depth:
                label = "..."
            else:
                label = esc(node["feature"])
            lines.append(f'n{me} [label="{label}"];')
            if node["feature"] is not None and depth < max_depth:
                for test, child in self._branches(node):
                    kid = walk(child, depth + 1)
                    lines.append(f'n{me} -> n{kid} [label="{esc(test)}"];')
            return me

        walk(self.tree_, 0)
        return "\n".join(lines + ["}"])
