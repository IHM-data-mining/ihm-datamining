"""État de session, garde-fous et graphiques. L'habillage (CSS, HTML) est dans ui_theme.py."""
import matplotlib

matplotlib.use("Agg")  # backend sans fenêtre, adapté à un serveur
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from matplotlib.colors import LinearSegmentedColormap
from sklearn.tree import export_text, plot_tree

import ui_theme as theme
from models import C45, CART
from ui_theme import INK, MUTED, RULE, SPECTRUM

# ---------------------------------------------------------------- Thème des graphiques
plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "axes.edgecolor": INK, "axes.labelcolor": INK, "axes.titlecolor": INK, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#E5EAF0", "grid.linewidth": 0.9, "axes.axisbelow": True,
    "axes.prop_cycle": matplotlib.cycler(color=SPECTRUM), "font.size": 11,
    "axes.titlesize": 13, "axes.titleweight": "bold", "axes.titlelocation": "left",
})
CMAP = LinearSegmentedColormap.from_list("prisme", ["#FFFFFF", "#C9D6FF", "#1F4FFF"])
CMAP_DIV = LinearSegmentedColormap.from_list("prisme_div", ["#FF4F6D", "#FFFFFF", "#1F4FFF"])

# ---------------------------------------------------------------- État de session
STATE_DEFAULTS = {
    "page": "Importation", "visited": [],
    "df_raw": None, "df_processed": None, "target_col": None, "target_error": None,
    "prep_config": None, "prep_log": [],
    "model": None, "metrics": None, "label_encoder": None, "model_id": 0,
    "algo": "KNN", "history": [], "last_prediction": None,
    "file_name": None, "file_signature": None, "load_warnings": [], "load_error": None,
    "dataset_id": 0, "uploader_key": 0,
}


def init_state():
    for key, value in STATE_DEFAULTS.items():
        if key not in st.session_state:
            st.session_state[key] = list(value) if isinstance(value, list) else value


def goto(page: str):
    """Callback de navigation (exécuté avant le rerun, donc l'étape change tout de suite)."""
    st.session_state.page = page


def invalidate_model():
    s = st.session_state
    s.model = s.metrics = s.label_encoder = s.last_prediction = None


def invalidate_processing():
    """Données ou cible modifiées : tout ce qui en dépend devient obsolète."""
    s = st.session_state
    s.df_processed = s.prep_config = None
    s.prep_log, s.history = [], []
    invalidate_model()


def reset_app():
    next_key = st.session_state.uploader_key + 1  # une nouvelle clé vide le file_uploader
    st.session_state.clear()
    init_state()
    st.session_state.uploader_key = next_key


def step_status():
    """Une case par étape : terminée ou non (affiche ✓ dans la navigation)."""
    s = st.session_state
    loaded = s.df_raw is not None
    return [loaded and s.target_col is not None,
            loaded and "Visualisation" in s.visited,
            s.df_processed is not None,
            s.model is not None,
            s.model is not None and "Évaluation" in s.visited,
            s.last_prediction is not None]


def summary_info():
    s = st.session_state
    if s.df_raw is None:
        return {"loaded": False}
    return {"loaded": True, "file": s.file_name, "rows": s.df_raw.shape[0], "cols": s.df_raw.shape[1],
            "status": [("Cible : " + str(s.target_col) if s.target_col else "Cible à choisir", s.target_col is not None),
                       ("Prétraitement appliqué" if s.df_processed is not None else "Prétraitement à faire", s.df_processed is not None),
                       ("Modèle : " + s.model["name"] if s.model else "Aucun modèle entraîné", s.model is not None)]}


# ---------------------------------------------------------------- Garde-fous
def require(data=False, target=False, processed=False, model=False) -> bool:
    """Affiche un avertissement avec un bouton vers l'étape manquante ; renvoie False si un prérequis manque."""
    s = st.session_state
    problem = None
    if (data or target or processed or model) and s.df_raw is None:
        problem = ("Aucun fichier chargé. Importez un fichier ou chargez un jeu de démonstration.", "Importation")
    elif (target or processed or model) and s.target_col is None:
        problem = ("La colonne cible n'est pas choisie. Choisissez-la à l'étape Importation.", "Importation")
    elif (processed or model) and s.df_processed is None:
        problem = ("Le prétraitement n'est pas validé. Cliquez sur « Appliquer le prétraitement » "
                   "(vous pouvez l'appliquer sans activer d'option).", "Prétraitement")
    elif model and s.model is None:
        problem = ("Aucun modèle entraîné. Entraînez-en un à l'étape Classification.", "Classification")
    if problem is None:
        return True
    st.warning(problem[0])
    st.button(f"Aller à l'étape {problem[1]}", key="guard_cta", on_click=goto, args=(problem[1],))
    return False


# ---------------------------------------------------------------- Données
def arrow_safe(df: pd.DataFrame) -> pd.DataFrame:
    """Évite les erreurs d'affichage sur les colonnes aux types mélangés."""
    out = df.copy()
    for c in out.columns:
        if out[c].dtype == object:
            out[c] = out[c].map(lambda v: None if pd.isna(v) else str(v))
    return out


def column_summary(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "Colonne": df.columns, "Type": df.dtypes.astype(str).values,
        "Manquantes": df.isna().sum().values,
        "% manquantes": (df.isna().mean() * 100).round(2).values,
        "Valeurs distinctes": df.nunique().values})


def show_column_summary(df: pd.DataFrame):
    st.dataframe(column_summary(df), hide_index=True, column_config={
        "% manquantes": st.column_config.ProgressColumn("% manquantes", min_value=0, max_value=100, format="%.1f %%")})


# ---------------------------------------------------------------- Graphiques
def show_figure(fig):
    st.pyplot(fig)
    plt.close(fig)  # libère la mémoire


def plot_distribution(series: pd.Series, colors=None):
    fig, ax = plt.subplots(figsize=(7, 3.6))
    if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
        ax.hist(series.replace([np.inf, -np.inf], np.nan).dropna(), bins=30, color=SPECTRUM[0], edgecolor="white")
        ax.set_ylabel("Effectif")
    else:
        counts = series.astype(str).where(series.notna(), "(manquant)").value_counts().head(20)
        bar_colors = [colors.get(str(c), SPECTRUM[0]) for c in counts.index] if colors else SPECTRUM[0]
        ax.barh(counts.index.astype(str), counts.values, color=bar_colors)
        ax.invert_yaxis()
        ax.set_xlabel("Effectif (20 modalités maximum)")
    ax.set_title(str(series.name))
    fig.tight_layout()
    show_figure(fig)


def plot_boxplot(series: pd.Series):
    fig, ax = plt.subplots(figsize=(7, 2.6))
    ax.boxplot(series.replace([np.inf, -np.inf], np.nan).dropna(), orientation="horizontal", patch_artist=True,
               boxprops={"facecolor": "#C9D6FF", "edgecolor": INK}, medianprops={"color": INK, "linewidth": 2},
               flierprops={"markerfacecolor": SPECTRUM[3], "markeredgecolor": SPECTRUM[3]})
    ax.set_yticks([])
    ax.set_title(f"Valeurs aberrantes possibles : {series.name}")
    fig.tight_layout()
    show_figure(fig)


def plot_correlation(df_num: pd.DataFrame):
    corr = df_num.iloc[:, :20].corr()
    fig, ax = plt.subplots(figsize=(7.5, 6.2))
    image = ax.imshow(corr, cmap=CMAP_DIV, vmin=-1, vmax=1)
    ax.grid(False)
    ax.set_xticks(range(len(corr)), corr.columns, rotation=90)
    ax.set_yticks(range(len(corr)), corr.columns)
    if len(corr) <= 10:
        for i in range(len(corr)):
            for j in range(len(corr)):
                ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=9, color=INK)
    fig.colorbar(image, ax=ax, fraction=0.046)
    fig.tight_layout()
    show_figure(fig)


def plot_scatter(df: pd.DataFrame, x: str, y: str, target):
    sample = df[[x, y] + ([target] if target else [])].replace([np.inf, -np.inf], np.nan).dropna()
    sample = sample.sample(min(len(sample), 3000), random_state=0)
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    if target and target in sample:
        colors = theme.class_colors(sample[target].astype(str).unique())
        for cls, part in sample.groupby(sample[target].astype(str)):
            ax.scatter(part[x], part[y], s=34, alpha=.8, color=colors[cls], label=cls, edgecolor="white", linewidth=.5)
        ax.legend(title=str(target), frameon=False, loc="best")
    else:
        ax.scatter(sample[x], sample[y], s=34, alpha=.8, color=SPECTRUM[0], edgecolor="white", linewidth=.5)
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    fig.tight_layout()
    show_figure(fig)


def plot_missing(df: pd.DataFrame):
    miss = (df.isna().mean() * 100).sort_values(ascending=False)
    miss = miss[miss > 0].head(20)
    fig, ax = plt.subplots(figsize=(7, max(1.6, 0.42 * len(miss) + 1)))
    ax.barh(miss.index.astype(str), miss.values, color=SPECTRUM[2])
    ax.invert_yaxis()
    ax.set_xlabel("% de valeurs manquantes")
    ax.set_xlim(0, max(10, float(miss.max()) * 1.15))
    fig.tight_layout()
    show_figure(fig)


def plot_hist_compare(before: pd.Series, after: pd.Series, name: str):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=False)
    for ax, data, title, color in ((axes[0], before, "Avant", SPECTRUM[7]), (axes[1], after, "Après", SPECTRUM[0])):
        ax.hist(pd.to_numeric(data, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna(), bins=25, color=color, edgecolor="white")
        ax.set_title(f"{title} : {name}")
    fig.tight_layout()
    show_figure(fig)


def plot_confusion(matrix, class_names):
    n = len(class_names)
    size = min(11, max(4.6, 0.7 * n))
    fig, ax = plt.subplots(figsize=(size, size * 0.85))
    ax.imshow(matrix, cmap=CMAP)
    ax.grid(False)
    ax.set_xticks(range(n), class_names, rotation=45, ha="right")
    ax.set_yticks(range(n), class_names)
    top = max(1, matrix.max())
    for i in range(n):
        for j in range(n):
            ax.text(j, i, int(matrix[i, j]), ha="center", va="center", fontsize=13, fontweight="bold",
                    color="white" if matrix[i, j] > top / 2 else INK)
    ax.set_xlabel("Classe prédite")
    ax.set_ylabel("Classe réelle")
    fig.tight_layout()
    show_figure(fig)


def plot_runs(history):
    labels = [f"#{i + 1} {h['Modèle']}" for i, h in enumerate(history)]
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    positions = np.arange(len(history))
    ax.bar(positions - 0.2, [h["Accuracy"] for h in history], 0.4, color=SPECTRUM[0], label="Accuracy")
    ax.bar(positions + 0.2, [h["F1 macro"] for h in history], 0.4, color=SPECTRUM[2], label="F1 macro")
    ax.set_xticks(positions, labels, rotation=20, ha="right")
    ax.set_ylim(0, 1.05)
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    show_figure(fig)


def show_tree(bundle):
    name, model = bundle["name"], bundle["model"]
    classes = [str(c) for c in bundle["label_encoder"].classes_]
    if name not in (CART, C45):
        st.info(f"{name} ne produit pas d'arbre. Entraînez un arbre C4.5 ou CART pour voir ses règles.")
        return
    depth = st.slider("Profondeur affichée", 1, 8, 3)
    st.caption("Si les données ont été mises à l'échelle, les seuils le sont aussi.")
    if name == CART:
        names = [classes[i] for i in model.classes_]  # gère une classe absente du train
        fig, ax = plt.subplots(figsize=(16, 8))
        plot_tree(model, feature_names=bundle["feature_names"], class_names=names, max_depth=depth,
                  filled=True, rounded=True, fontsize=9, ax=ax)
        show_figure(fig)
        text = export_text(model, feature_names=bundle["feature_names"], class_names=names, max_depth=50)
        importances = pd.Series(model.feature_importances_, index=bundle["feature_names"])
        st.write("**Importance des variables**")
        st.bar_chart(importances.sort_values(ascending=False).head(15), color=SPECTRUM[0])
    else:
        st.graphviz_chart(model.to_dot(classes, max_depth=depth))
        text = model.to_text(classes)
    with st.expander("Règles de l'arbre complet (texte)"):
        st.code(text, language="text")
    st.download_button("Télécharger les règles", text, file_name="arbre.txt")
