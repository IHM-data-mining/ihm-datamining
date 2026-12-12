import streamlit as st
from core.data_loader import load_data
from core import exploration as ex
from core import preprocessing as pp
import pandas as pd
from core import knn, naive_bayes as nb, decision_tree as dt
from core import evaluation as ev

from pathlib import Path

st.set_page_config(page_title="IHM Data Mining", page_icon="📊", layout="wide")

# ------ Style de l'interface (les graphiques gardent leur affichage d'origine) ------
st.markdown(f"<style>{(Path(__file__).parent / 'assets' / 'style.css').read_text(encoding='utf-8')}</style>",
            unsafe_allow_html=True)

st.markdown("""
<div class="hero">
  <span class="badge">Projet Data Mining</span>
  <h1>IHM Data Mining</h1>
  <p>Prétraitement, classification et évaluation de modèles : KNN, Naïve Bayes, C4.5 et CART.</p>
</div>
""", unsafe_allow_html=True)

S = st.session_state   # la « mémoire » de l'application entre deux clics

st.sidebar.markdown("""
<div class="sidebar-brand">
  <div class="logo">DM</div>
  <div><div class="name">Data Mining</div><div class="sub">Pipeline de classification</div></div>
</div>
""", unsafe_allow_html=True)
page = st.sidebar.radio("Étapes", ["1. Import", "2. Visualisation", "3. Prétraitement",
                                   "4. Classification", "5. Évaluation", "6. Prédiction"])

# ------1. Import -data_loader.py--------------
if page == "1. Import":
    st.header("1. Importer des données")
    fichier = st.file_uploader("Choisir un fichier CSV, Excel ou ARFF", type=["csv", "xlsx", "arff"])
    if fichier is not None and S.get("nom_fichier") != fichier.name:
        S.df = load_data(fichier)          # on ne recharge que si c'est un nouveau fichier
        S.nom_fichier = fichier.name
    if "df" in S:
        st.success(f"{S.nom_fichier} : {S.df.shape[0]} lignes, {S.df.shape[1]} colonnes")
        st.dataframe(S.df.head(10))
    else:
        st.info("Aucun fichier chargé.")
#-----2. visualisation - exploration.py--------
elif page == "2. Visualisation":
    st.header("2. Visualiser les données")
    if "df" not in S:
        st.warning("Importe d'abord un fichier (page 1).")
        st.stop()
    df = S.df

    st.subheader("Aperçu et types")                 # TP-1 étape 1
    st.dataframe(df.head())
    st.dataframe(ex.columns_info(df))

    st.subheader("Statistiques descriptives")       # describe(include="all")
    st.dataframe(ex.describe_all(df))

    st.subheader("Valeurs manquantes et doublons")  # étapes 2 et 3
    st.dataframe(ex.missing_summary(df))
    st.write("Nombre de lignes dupliquées :", int(df.duplicated().sum()))

    st.subheader("Attributs catégoriels")           # étape 4
    cat_cols = ex.get_categorical_columns(df)
    if cat_cols:
        col = st.selectbox("Attribut", cat_cols)
        st.dataframe(ex.categorical_distribution(df, col))
        st.pyplot(ex.plot_categorical_distribution(df, col))
    else:
        st.info("Aucun attribut catégoriel.")

    st.subheader("Les 5 valeurs et les box plots")  # étape 5
    num_cols = ex.get_numeric_columns(df, exclude_binary=True)
    st.dataframe(ex.five_values(df, num_cols))
    st.pyplot(ex.plot_boxplots(df, num_cols))

    st.subheader("Histogrammes")
    st.pyplot(ex.plot_histograms(df, num_cols))

    st.subheader("Corrélation")                     # question 3 du TP-1
    st.pyplot(ex.plot_correlation_heatmap(df))
    st.write("Paires très corrélées (|r| ≥ 0,8) :")
    st.dataframe(ex.high_correlation_pairs(df, 0.8))

#-----3. Prétraitement preprocessing.py--------
elif page == "3. Prétraitement":
    st.header("3. Prétraitement")
    if "df" not in S:
        st.warning("Importe d'abord un fichier (page 1).")
        st.stop()

    # ---------- A. Nettoyage de tout le dataset (avant la séparation) ----------
    st.subheader("A. Nettoyage du dataset")

    col = st.selectbox("Colonne à convertir", S.df.columns)
    vers = st.selectbox("Nouveau type", ["numeric", "int", "category"])
    if st.button("Convertir"):
        S.df = pp.convert_column_type(S.df, col, vers)
        st.success(f"{col} converti en {vers}. Manquants : {int(S.df[col].isna().sum())}")

    a_supprimer = st.multiselect("Colonnes à supprimer", S.df.columns)
    if st.button("Supprimer les colonnes"):
        S.df = pp.drop_columns(S.df, a_supprimer)
        st.success(f"Supprimées : {a_supprimer}")

    if st.button("Supprimer les doublons"):
        avant = len(S.df)
        S.df = pp.drop_duplicates(S.df)
        st.success(f"{avant - len(S.df)} doublon(s) supprimé(s)")

    if st.button("Harmoniser les catégories (espaces, majuscules)"):
        S.df = pp.clean_categorical_values(S.df)
        st.success("Catégories harmonisées")

    st.markdown("**Remplacer des valeurs** (même catégorie écrite autrement)")
    col_r = st.selectbox("Colonne", S.df.select_dtypes(exclude="number").columns, key="col_r")
    valeurs = sorted(S.df[col_r].dropna().astype(str).unique())
    anciennes = st.multiselect("Valeurs à remplacer", valeurs)
    nouvelle = st.text_input("Remplacer par")
    if st.button("Remplacer"):
        S.df = pp.replace_values(S.df, col_r, {v: nouvelle for v in anciennes})
        st.success(f"{anciennes} remplacé(s) par '{nouvelle}' dans {col_r}")
    st.markdown("**Valeurs impossibles → valeurs manquantes**")
    col_v = st.selectbox("Colonne numérique", S.df.select_dtypes(include="number").columns, key="col_v")
    vmin = st.number_input("Valeur minimum possible", value=0.0, key="vmin")
    vmax = st.number_input("Valeur maximum possible", value=120.0, key="vmax")
    if st.button("Marquer comme manquantes"):
        S.df, n = pp.mark_impossible_as_missing(S.df, col_v, vmin, vmax)
        st.success(f"{n} valeur(s) de {col_v} remplacée(s) par une valeur manquante")
    st.write(f"Dataset actuel : {S.df.shape[0]} lignes, {S.df.shape[1]} colonnes")
    st.dataframe(S.df.head())
    vides = pp.columns_with_too_many_missing(S.df, 0.5)
    if vides:
        st.warning(f"Colonnes avec plus de 50 % de valeurs manquantes (à supprimer ?) : {vides}")

    # ---------- B. Préparation sans fuite (Train / Test) ----------
    st.subheader("B. Séparation Train / Test et traitements")
    cible = st.selectbox("Attribut cible (classe)", S.df.columns, index=len(S.df.columns) - 1)
    num_strategy = st.selectbox("Valeurs manquantes numériques", ["median", "mean"])
    outliers = st.selectbox("Valeurs aberrantes (IQR)", ["none", "cap", "remove"])
    outlier_cols = st.multiselect("Colonnes concernées par l'IQR",
                                  ex.get_numeric_columns(S.df, exclude_binary=True, exclude=[cible]))
    scaling = st.selectbox("Normalisation", ["standard", "none", "minmax"])
    test_size = st.slider("Taille du Test", 0.1, 0.4, 0.2, 0.05)
    stratify = st.checkbox("Stratifier selon la classe", value=False)

    if pd.api.types.is_numeric_dtype(S.df[cible]) and S.df[cible].nunique() > 20:
        st.error(f"'{cible}' est une variable continue ({S.df[cible].nunique()} valeurs différentes) : "
                 "choisis une cible catégorielle (la classification prédit une classe).")
        st.stop()
     
    if st.button("Préparer les données"):
        prep = pp.Preprocessor(num_strategy=num_strategy, outliers=outliers,
                               outlier_cols=outlier_cols or None, scaling=scaling)
        S.data = pp.prepare_train_test(S.df, cible, prep, test_size=test_size, stratify=stratify)

    if "data" in S:
        d = S.data
        st.success(f"Train : {d.X_train.shape}  |  Test : {d.X_test.shape}  |  classes : {d.class_names}")
        for note in d.notes:
            st.info(note)
        st.dataframe(d.X_train.head())

#-----3. Classification - knn, naive_bayes, decision_tree.py--------
elif page == "4. Classification":
    st.header("4. Classification")
    if "data" not in S:
        st.warning("Prépare d'abord les données (page 3).")
        st.stop()
    d = S.data
    if "modeles" not in S:
        S.modeles = {}

    algo = st.selectbox("Algorithme", ["KNN", "Naïve Bayes", "C4.5", "CART"])

    if algo == "KNN":
        k_values, accuracies, meilleur_k = knn.courbe_k(d.X_train, d.y_train)
        st.line_chart(pd.DataFrame({"exactitude (validation croisée)": accuracies}, index=k_values))
        k = st.slider("Nombre de voisins k", 1, 20, meilleur_k)
        st.write(f"Meilleur k (validation croisée sur Train) : {meilleur_k}")
        if st.button("Entraîner le KNN"):
            S.modeles[f"KNN (k={k})"] = knn.train(d.X_train, d.y_train, k)
            st.success(f"KNN (k={k}) entraîné")

    elif algo == "Naïve Bayes":
        variante = st.radio("Variante", ["gaussian", "categorical"])
        if st.button("Entraîner le Naïve Bayes"):
            nom = "GaussianNB" if variante == "gaussian" else "CategoricalNB"
            S.modeles[nom] = nb.entrainer(variante, d.X_train, d.y_train)
            st.success(f"{nom} entraîné")

    else:  # C4.5 ou CART
        critere = "entropy" if algo == "C4.5" else "gini"
        resultats = dt.metrics_by_depth(d.X_train, d.y_train, d.X_test, d.y_test, critere)
        tableau = pd.DataFrame(resultats).set_index("profondeur")
        st.line_chart(tableau[["accuracy_train", "accuracy", "precision", "recall", "f1"]])
        meilleure = dt.meilleure_profondeur(resultats)
        p = st.slider("Profondeur maximale", 1, len(resultats), meilleure)
        st.write(f"Meilleure profondeur (exactitude Test) : {meilleure}")

        ecart = tableau.loc[p, "accuracy_train"] - tableau.loc[p, "accuracy"]
        if ecart > 0.10:
            st.warning(f"Écart Train/Test = {ecart:.2f} : risque de surapprentissage.")

        if st.button(f"Entraîner {algo}"):
            modele = dt.train(d.X_train, d.y_train, critere, p)
            S.modeles[f"{algo} (profondeur {p})"] = modele
            st.success(f"{algo} (profondeur {p}) entraîné")
            st.pyplot(dt.plot_arbre(modele, d.X_train.columns, d.class_names))
            st.caption("Seuils de l'arbre dans l'unité d'origine "
                        "(les données sont normalisées pour le KNN) :")
            st.dataframe(dt.seuils_originaux(modele, list(d.X_train.columns), d.preprocessor),hide_index=True)

    if S.modeles:
        st.write("Modèles entraînés :", list(S.modeles))

#-----5. Évaluation - evaluation.py--------
elif page == "5. Évaluation":
    st.header("5. Évaluation sur le Test")
    if not S.get("modeles"):
        st.warning("Entraîne d'abord au moins un modèle (page 4).")
        st.stop()
    d = S.data

    resultats = [ev.evaluer(nom, modele, d.X_test, d.y_test, d.class_names)
                 for nom, modele in S.modeles.items()]

    st.subheader("Comparaison des modèles")
    comp = ev.comparer(resultats)
    st.dataframe(comp["tableau"])
    st.pyplot(comp["figure"])
    st.success(f"Meilleur modèle selon {comp['critere']} : {comp['meilleur']}")

    st.subheader("Détail d'un modèle")
    choix = st.selectbox("Modèle", [r["nom"] for r in resultats])
    r = next(r for r in resultats if r["nom"] == choix)
    st.pyplot(r["figures"]["metriques"])
    st.write("Matrice de confusion (lignes = classe réelle, colonnes = classe prédite)")
    st.dataframe(r["matrice_confusion"])
    st.pyplot(r["figures"]["confusion"])
    st.write("Rapport par classe")
    st.dataframe(r["rapport"])
    st.pyplot(r["figures"]["roc"])

#-----6. Prédiction - evaluation.py--------
elif page == "6. Prédiction":
    st.header("6. Prédire la classe d'une nouvelle donnée")
    if not S.get("modeles"):
        st.warning("Entraîne d'abord au moins un modèle (page 4).")
        st.stop()
    d = S.data
    nom = st.selectbox("Modèle", list(S.modeles))
    modele = S.modeles[nom]

    st.write("Saisis les valeurs de la nouvelle donnée (valeurs brutes, avant prétraitement) :")
    brut = d.X_train_raw
    nouvelle = {}
    for col in brut.columns:
        if pd.api.types.is_numeric_dtype(brut[col]):
            valeurs = brut[col].dropna()
            if (valeurs == valeurs.round()).all():      # la colonne ne contient que des entiers
                nouvelle[col] = st.number_input(col, value=int(valeurs.median()), step=1)
            else:
                nouvelle[col] = st.number_input(col, value=float(valeurs.median()))
        else:
            options = sorted(brut[col].dropna().astype(str).unique())
            nouvelle[col] = st.selectbox(col, options)

    if st.button("Prédire"):
        x = d.transform_new(nouvelle)          # même prétraitement que le Train
        classe = d.decode(modele.predict(x))[0]
        st.success(f"Classe prédite par {nom} : {classe}")
        st.write("Probabilités par classe :")
        st.dataframe(ev.tableau_probas(modele, x, d.class_names))