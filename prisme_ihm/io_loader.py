"""Chargement des fichiers. Aucune dépendance à Streamlit.

Contrat : load_dataset(contenu_en_octets, nom_du_fichier, ...) -> (DataFrame, liste d'avertissements)
"""
import io
import re

import numpy as np
import pandas as pd

MARQUEURS_MANQUANTS = ["?", ""]


def _decoder(data: bytes) -> str:
    """Décode du texte : UTF-8 d'abord, sinon Latin-1 (fréquent avec Excel en français)."""
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return data.decode("latin-1")


def _load_csv(data: bytes, sep, decimal: str) -> pd.DataFrame:
    # sep=None : pandas détecte le séparateur (nécessite le moteur "python")
    return pd.read_csv(io.StringIO(_decoder(data)), sep=sep, engine="python",
                       decimal=decimal, na_values=MARQUEURS_MANQUANTS,
                       skipinitialspace=True)


def _load_excel(data: bytes, ext: str):
    # openpyxl lit les .xlsx, xlrd lit les anciens .xls
    engine = "openpyxl" if ext == "xlsx" else "xlrd"
    classeur = pd.ExcelFile(io.BytesIO(data), engine=engine)
    avert = []
    if len(classeur.sheet_names) > 1:
        avert.append(f"Le classeur contient {len(classeur.sheet_names)} feuilles : "
                     f"seule la première ('{classeur.sheet_names[0]}') est chargée.")
    return classeur.parse(0, na_values=["?"]), avert


def _load_arff(data: bytes) -> pd.DataFrame:
    texte = _decoder(data)
    try:
        from scipy.io import arff
        enregistrements, _ = arff.loadarff(io.StringIO(texte))
        df = pd.DataFrame(enregistrements)
        # SciPy renvoie les attributs nominaux sous forme d'octets (b'yes')
        for col in df.columns:
            if df[col].map(lambda v: isinstance(v, bytes)).any():
                df[col] = df[col].map(lambda v: v.decode("utf-8") if isinstance(v, bytes) else v)
        return df.replace("?", np.nan)
    except Exception as erreur_scipy:
        # SciPy ne lit ni les attributs 'string' ni le format creux : repli sur liac-arff
        try:
            import arff as liac
        except ImportError:
            raise ValueError(f"Lecture ARFF impossible avec SciPy ({erreur_scipy}). "
                             "Installez liac-arff : pip install liac-arff") from erreur_scipy
        contenu = liac.loads(texte)
        return pd.DataFrame(contenu["data"], columns=[a[0] for a in contenu["attributes"]])


def load_dataset(data: bytes, filename: str, sep=None, decimal: str = "."):
    """Point d'entrée unique : choisit le lecteur selon l'extension."""
    ext = filename.lower().rsplit(".", 1)[-1]
    avert = []
    if ext == "csv":
        df = _load_csv(data, sep, decimal)
    elif ext in ("xlsx", "xls"):
        df, avert = _load_excel(data, ext)
    elif ext == "arff":
        df = _load_arff(data)
    else:
        raise ValueError(f"Format non supporté : .{ext}")

    if df.empty:
        raise ValueError("Le fichier ne contient aucune donnée.")
    df.columns = [str(c).strip() for c in df.columns]
    if df.columns.duplicated().any():
        raise ValueError("Deux colonnes portent le même nom.")
    # Les dates sont converties en texte (aucun traitement temporel n'est prévu)
    for col in df.select_dtypes(include=["datetime", "datetimetz"]).columns:
        df[col] = df[col].astype(str).where(df[col].notna(), np.nan)
        avert.append(f"La colonne date '{col}' est traitée comme catégorielle.")
    if df.shape[1] < 2:
        avert.append("Une seule colonne détectée : vérifiez le séparateur CSV.")
    return df.reset_index(drop=True), avert


DEMOS = ["Iris", "Iris bruité", "Vin", "Cancer du sein"]


def demo_dataset(name: str):
    """Jeux de démonstration (scikit-learn, hors ligne). Renvoie (df, avertissements, colonne cible)."""
    from sklearn.datasets import load_breast_cancer, load_iris, load_wine
    loaders = {"Iris": load_iris, "Iris bruité": load_iris, "Vin": load_wine, "Cancer du sein": load_breast_cancer}
    data = loaders[name](as_frame=True)
    df = data.data.copy()
    df.columns = [re.sub(r"_cm$", "", re.sub(r"[^0-9a-zA-Z]+", "_", c).strip("_")) for c in df.columns]
    df["classe"] = pd.Series(data.target).map(dict(enumerate(data.target_names))).astype(str).to_numpy()
    warnings = []
    if name == "Iris bruité":
        # Défauts ajoutés volontairement pour montrer chaque technique de prétraitement
        rng = np.random.default_rng(7)
        assert {"sepal_length", "petal_width"} <= set(df.columns)
        df["site"] = rng.choice(["nord", "sud", "est"], len(df))
        for col in ("sepal_length", "petal_width", "site"):
            df.loc[rng.choice(len(df), 9, replace=False), col] = np.nan
        df.loc[[10, 60], "sepal_length"] = [58.0, 61.0]  # valeurs aberrantes
        df = pd.concat([df, df.iloc[rng.choice(len(df), 8, replace=False)]], ignore_index=True)  # doublons
        warnings.append("Jeu « Iris bruité » : valeurs manquantes, doublons, valeurs aberrantes et une colonne catégorielle ont été ajoutés pour tester le prétraitement.")
    return df.reset_index(drop=True), warnings, "classe"
