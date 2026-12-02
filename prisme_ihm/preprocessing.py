"""Prétraitement (TP1). Aucune dépendance à Streamlit.

>>> PLACEHOLDER À BRANCHER : le responsable TP1 peut remplacer le contenu des
fonctions, à condition de garder ces signatures :
    clean_rows(df, target, config)            -> (df, journal)
    Preprocessor(config).fit_transform(X, y)  -> (X_train, y_train)   # apprend sur le TRAIN
    Preprocessor.transform(X)                 -> X                    # TEST / nouvelle donnée
    preview(df, target, config)               -> (df_apercu, journal)
"""
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, OrdinalEncoder, StandardScaler

DEFAULT_CONFIG = {
    "drop_columns": [],
    "drop_duplicates": False,
    "drop_missing_rows": False,
    "num_impute": "aucune",      # aucune | moyenne | mediane | mode
    "cat_impute": "aucune",      # aucune | mode | inconnu
    "outlier_method": "aucune",  # aucune | iqr | zscore
    "outlier_action": "plafonner",  # plafonner | supprimer
    "outlier_threshold": 1.5,
    "scaling": "aucune",         # aucune | minmax | standard
    "encoding": "aucun",         # aucun | onehot | ordinal
}


def split_column_types(X: pd.DataFrame):
    """Sépare les colonnes numériques des colonnes catégorielles (booléens inclus)."""
    num = [c for c in X.columns
           if pd.api.types.is_numeric_dtype(X[c]) and not pd.api.types.is_bool_dtype(X[c])]
    return num, [c for c in X.columns if c not in num]


def normalize_types(X: pd.DataFrame) -> pd.DataFrame:
    """Infinis -> NaN ; catégories -> texte (les NaN restent des NaN)."""
    X = X.copy()
    num, cat = split_column_types(X)
    for c in num:
        X[c] = X[c].astype(float).replace([np.inf, -np.inf], np.nan)
    for c in cat:
        X[c] = X[c].astype(object).map(lambda v: np.nan if pd.isna(v) else str(v))
    return X


def clean_rows(df: pd.DataFrame, target: str, config: dict):
    """Opérations qui n'apprennent aucune statistique : sûres AVANT le découpage."""
    journal = []
    out = df.drop(columns=[c for c in config["drop_columns"] if c != target])
    if config["drop_columns"]:
        journal.append(f"Colonnes exclues : {', '.join(config['drop_columns'])}")

    n = len(out)
    out = out.dropna(subset=[target])
    if len(out) < n:
        journal.append(f"{n - len(out)} ligne(s) sans classe supprimée(s)")
    if config["drop_duplicates"]:
        n = len(out)
        out = out.drop_duplicates()
        journal.append(f"{n - len(out)} doublon(s) supprimé(s)")
    if config["drop_missing_rows"]:
        n = len(out)
        out = out.dropna()
        journal.append(f"{n - len(out)} ligne(s) incomplète(s) supprimée(s)")
    return out.reset_index(drop=True), journal


class Preprocessor:
    """Transformations dont les paramètres sont appris (fit) puis réutilisés."""

    def __init__(self, config: dict):
        self.config = dict(config)

    # ---------- apprentissage ----------
    def fit_transform(self, X: pd.DataFrame, y):
        X = normalize_types(X)
        y = np.asarray(y)
        cfg = self.config
        self.journal = []
        self.input_columns = list(X.columns)
        self.num_cols, self.cat_cols = split_column_types(X)

        empty = [c for c in X.columns if X[c].isna().all()]
        if empty:
            raise ValueError(f"Colonne(s) entièrement vide(s), à exclure : {', '.join(empty)}")

        # 1) Valeurs de remplacement
        self.fill = {}
        for c in self.num_cols:
            if cfg["num_impute"] == "moyenne":
                self.fill[c] = X[c].mean()
            elif cfg["num_impute"] == "mediane":
                self.fill[c] = X[c].median()
            elif cfg["num_impute"] == "mode":
                self.fill[c] = X[c].mode().iloc[0]
        for c in self.cat_cols:
            if cfg["cat_impute"] == "mode":
                self.fill[c] = X[c].mode().iloc[0]
            elif cfg["cat_impute"] == "inconnu":
                self.fill[c] = "Inconnu"
        n_missing = int(X[list(self.fill)].isna().sum().sum())
        X = self._impute(X)
        if self.fill:
            self.journal.append(f"{n_missing} valeur(s) manquante(s) imputée(s)")

        # 2) Bornes des valeurs aberrantes
        self.bounds = {}
        if cfg["outlier_method"] != "aucune":
            k = cfg["outlier_threshold"]
            for c in self.num_cols:
                if cfg["outlier_method"] == "iqr":
                    q1, q3 = X[c].quantile([0.25, 0.75])
                    spread = q3 - q1
                    low, high = q1 - k * spread, q3 + k * spread
                else:  # z-score
                    spread = X[c].std()
                    low, high = X[c].mean() - k * spread, X[c].mean() + k * spread
                if spread > 0:  # évite de tout écraser sur les colonnes quasi constantes
                    self.bounds[c] = (low, high)

            outside = pd.DataFrame(
                {c: (X[c] < lo) | (X[c] > hi) for c, (lo, hi) in self.bounds.items()},
                index=X.index)
            if cfg["outlier_action"] == "supprimer":
                keep = ~outside.any(axis=1).to_numpy()
                X, y = X.loc[keep], y[keep]
                self.journal.append(f"{int((~keep).sum())} ligne(s) aberrante(s) retirée(s)")
            else:
                X = self._clip(X)
                self.journal.append(f"{int(outside.sum().sum())} valeur(s) aberrante(s) plafonnée(s)")
        if X.empty:
            raise ValueError("Le prétraitement a supprimé toutes les lignes.")

        # 3) Normalisation / standardisation
        self.scaler = None
        if cfg["scaling"] != "aucune" and self.num_cols:
            self.scaler = MinMaxScaler() if cfg["scaling"] == "minmax" else StandardScaler()
            self.scaler.fit(X[self.num_cols])
            self.journal.append(f"Mise à l'échelle : {cfg['scaling']}")

        # 4) Encodage des variables explicatives catégorielles
        self.encoder = None
        if cfg["encoding"] != "aucun" and self.cat_cols:
            if X[self.cat_cols].isna().any().any():
                raise ValueError("Imputez les valeurs catégorielles manquantes avant l'encodage.")
            if cfg["encoding"] == "onehot":
                self.encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
            else:  # catégorie jamais vue -> -1
                self.encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
            self.encoder.fit(X[self.cat_cols])
            self.journal.append(f"Encodage : {cfg['encoding']}")

        return self._scale_encode(X), y

    # ---------- application ----------
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Applique les paramètres appris. Ne supprime JAMAIS de ligne."""
        X = normalize_types(X[self.input_columns])
        # Une colonne entièrement vide pourrait changer de type : on le rétablit
        for c in self.num_cols:
            X[c] = pd.to_numeric(X[c])
        X = self._impute(X)
        if self.config["outlier_action"] == "plafonner":
            X = self._clip(X)
        return self._scale_encode(X)

    def _impute(self, X):
        X = X.copy()
        for c, value in self.fill.items():
            X[c] = X[c].fillna(value)
        return X

    def _clip(self, X):
        X = X.copy()
        for c, (low, high) in self.bounds.items():
            X[c] = X[c].clip(low, high)
        return X

    def _scale_encode(self, X):
        X = X.copy()
        if self.scaler is not None:
            X[self.num_cols] = self.scaler.transform(X[self.num_cols])
        if self.encoder is not None:
            values = self.encoder.transform(X[self.cat_cols])
            names = (self.encoder.get_feature_names_out(self.cat_cols)
                     if self.config["encoding"] == "onehot" else self.cat_cols)
            encoded = pd.DataFrame(values, columns=names, index=X.index)
            X = pd.concat([X.drop(columns=self.cat_cols), encoded], axis=1)
            if X.columns.duplicated().any():
                raise ValueError("L'encodage crée des noms de colonnes en double : renommez-les.")
        return X


def preview(df: pd.DataFrame, target: str, config: dict):
    """Aperçu avant/après sur tout le dataset. Sert à l'AFFICHAGE, pas à l'entraînement."""
    clean, journal = clean_rows(df, target, config)
    if clean.empty:
        raise ValueError("Le nettoyage a supprimé toutes les lignes.")
    X, y = clean.drop(columns=target), clean[target]
    if X.shape[1] == 0:
        raise ValueError("Il ne reste aucune colonne explicative.")
    prep = Preprocessor(config)
    X_new, y_new = prep.fit_transform(X, y.to_numpy())
    result = X_new.reset_index(drop=True)
    result[target] = y_new
    return result, journal + prep.journal
