"""Prisme : IHM de prétraitement et de classification.  Lancement : streamlit run app.py

app.py        les 6 pages et la navigation (affichage seulement)
ui_theme.py   identité visuelle (CSS, icônes, composants HTML)
ui_components état de session, garde-fous, graphiques
io_loader.py  lecture CSV / Excel / ARFF       preprocessing.py  prétraitement (TP1)
models.py     entraînement, évaluation         c45.py            arbre C4.5
"""
import hashlib

import pandas as pd
import streamlit as st

import ui_components as ui
import ui_theme as theme
from io_loader import DEMOS, demo_dataset, load_dataset
from models import C45, CART, KNN, MODEL_NAMES, NB, predict_one, train_and_evaluate
from preprocessing import DEFAULT_CONFIG, preview, split_column_types

# set_page_config doit être le premier appel Streamlit
st.set_page_config(page_title="Prisme · Classification de données", page_icon="🔺",
                   layout="wide", initial_sidebar_state="expanded")
ui.init_state()
S = st.session_state


# =================================================================== 1. IMPORTATION
def on_target_change():
    """Callback du sélecteur de cible : valide puis invalide les étapes dépendantes."""
    choice = S.get(f"target_{S.dataset_id}")
    if not choice or choice == S.target_col:
        return
    if S.df_raw[choice].nunique() < 2:
        S.target_error = f"La colonne « {choice} » ne contient qu'une seule valeur : choisissez une colonne avec au moins 2 classes."
        return
    S.target_error = None
    ui.invalidate_processing()
    S.target_col = choice


def install_dataset(df, name, signature, warnings, target=None):
    ui.invalidate_processing()
    S.df_raw, S.file_name, S.file_signature = df, name, signature
    S.target_col, S.target_error = target, None
    S.load_warnings, S.load_error = warnings, None
    S.dataset_id += 1  # nouvelles clés de widgets pour la cible
    S.visited = []


def load_demo(name):
    df, warnings, target = demo_dataset(name)
    install_dataset(df, f"{name} (démo)", ("demo", name), warnings, target)
    S.uploader_key += 1  # vide la zone de dépôt pour ne pas recharger l'ancien fichier


def handle_upload(uploaded, separator, decimal):
    """Ne relit le fichier que s'il (ou les options CSV) a changé."""
    if uploaded is None:
        return
    content = uploaded.getvalue()
    signature = (uploaded.name, hashlib.md5(content).hexdigest(), separator, decimal)
    if signature == S.file_signature:
        return
    try:
        df, warnings = load_dataset(content, uploaded.name, separator, decimal)
    except Exception as error:
        S.load_error = f"Impossible de lire « {uploaded.name} » : {error}"
        return
    install_dataset(df, uploaded.name, signature, warnings)


def page_import():
    theme.hero()
    left, right = st.columns([5, 7], gap="large")

    with left:
        with theme.card("source"):
            theme.section_title("upload", "Votre fichier", "CSV, Excel sur une seule feuille ou ARFF.")
            uploaded = st.file_uploader("Fichier de données", type=["csv", "xlsx", "xls", "arff"],
                                        key=f"uploader_{S.uploader_key}", label_visibility="collapsed")
            theme.format_chips()
            with st.expander("Options de lecture du CSV"):
                separators = {"Détection automatique": None, "Virgule ,": ",", "Point-virgule ;": ";",
                              "Tabulation": "\t", "Barre verticale |": "|"}
                sep_label = st.selectbox("Séparateur de colonnes", list(separators))
                decimal = st.selectbox("Séparateur décimal", [".", ","])
            st.markdown("**Pas de fichier sous la main ?** Chargez un jeu de démonstration.")
            for pair in (DEMOS[:2], DEMOS[2:]):
                for col, name in zip(st.columns(2), pair):
                    col.button(name, key=f"demo_{name}", on_click=load_demo, args=(name,))
            handle_upload(uploaded, separators[sep_label], decimal)
            if S.load_error:
                st.error(S.load_error)
                if S.df_raw is not None:
                    st.info(f"Le dataset précédent ({S.file_name}) reste actif.")

        with theme.card("target"):
            theme.section_title("target", "Colonne cible", "La classe que le modèle devra prédire.")
            if S.df_raw is None:
                theme.hint("Chargez un fichier pour choisir la colonne cible.")
            else:
                options = list(S.df_raw.columns)
                index = options.index(S.target_col) if S.target_col in options else None
                st.selectbox("Colonne à prédire", options, index=index, placeholder="Choisissez la colonne cible",
                             key=f"target_{S.dataset_id}", on_change=on_target_change)
                if S.target_error:
                    st.error(S.target_error)
                if S.target_col:
                    target = S.df_raw[S.target_col]
                    theme.class_bar(target)
                    if target.nunique() > 20:
                        st.warning("Plus de 20 valeurs distinctes : est-ce bien une classe, et non une mesure continue ou un identifiant ?")
                    if target.isna().any():
                        st.info(f"{int(target.isna().sum())} ligne(s) sans classe seront ignorées à l'entraînement.")
            st.button("Passer à la visualisation", key="import_next", type="primary",
                      disabled=S.target_col is None, on_click=ui.goto, args=("Visualisation",))

    with right:
        if S.df_raw is None:
            theme.empty_state()
            return
        df = S.df_raw
        for message in S.load_warnings:
            st.warning(message)
        missing, dups = int(df.isna().sum().sum()), int(df.duplicated().sum())
        theme.kpi_strip([("rows", "Lignes", theme.fr_int(len(df)), False),
                         ("cols", "Colonnes", theme.fr_int(df.shape[1]), False),
                         ("alert", "Valeurs manquantes", theme.fr_int(missing), missing > 0),
                         ("copy", "Doublons", theme.fr_int(dups), dups > 0)])
        tab_preview, tab_cols = st.tabs(["Aperçu des données", "Colonnes et types"])
        with tab_preview:
            st.dataframe(ui.arrow_safe(df.head(100)), height=460)
            st.caption(f"Les 100 premières lignes sur {theme.fr_int(len(df))}.")
        with tab_cols:
            ui.show_column_summary(df)


# =================================================================== 2. VISUALISATION
def page_explore():
    if not ui.require(data=True):
        return
    df = S.df_raw
    missing, dups = int(df.isna().sum().sum()), int(df.duplicated().sum())
    theme.kpi_strip([("rows", "Lignes", theme.fr_int(len(df)), False),
                     ("cols", "Colonnes", theme.fr_int(df.shape[1]), False),
                     ("alert", "Valeurs manquantes", theme.fr_int(missing), missing > 0),
                     ("copy", "Doublons", theme.fr_int(dups), dups > 0)])
    num, cat = split_column_types(df)
    tab_data, tab_cols, tab_stats, tab_plots = st.tabs(["Données", "Colonnes et valeurs manquantes", "Statistiques", "Graphiques"])
    with tab_data:
        st.dataframe(ui.arrow_safe(df), height=520)
    with tab_cols:
        left, right = st.columns([6, 5], gap="large")
        with left:
            ui.show_column_summary(df)
        with right:
            if missing:
                st.write("**Colonnes concernées par les valeurs manquantes**")
                ui.plot_missing(df)
            else:
                theme.note("<b>Aucune valeur manquante.</b> Vous pouvez passer l'imputation.")
    with tab_stats:
        if num:
            st.subheader("Variables numériques")
            st.dataframe(df[num].describe().T)
        if cat:
            st.subheader("Variables catégorielles")
            st.dataframe(ui.arrow_safe(df[cat].astype(object).describe().T))
    with tab_plots:
        colors = theme.class_colors(df[S.target_col].astype(str).unique()) if S.target_col else None
        column = st.selectbox("Variable à explorer", list(df.columns))
        left, right = st.columns(2, gap="large")
        with left:
            ui.plot_distribution(df[column], colors if column == S.target_col else None)
        with right:
            if column in num:
                ui.plot_boxplot(df[column])
            elif S.target_col:
                st.write("**Répartition de la cible**")
                ui.plot_distribution(df[S.target_col], colors)
        if len(num) >= 2:
            st.subheader("Relation entre deux variables")
            c1, c2 = st.columns(2)
            x = c1.selectbox("Axe horizontal", num, index=0)
            y = c2.selectbox("Axe vertical", num, index=1)
            ui.plot_scatter(df, x, y, S.target_col)
            st.subheader("Corrélations")
            ui.plot_correlation(df[num])


# =================================================================== 3. PRÉTRAITEMENT
def pick(label, mapping, current, help=None):
    """Contrôle segmenté lisible ; garde la valeur courante si l'utilisateur désélectionne."""
    value = st.segmented_control(label, list(mapping), default=current, format_func=mapping.get, help=help)
    return value or current


def page_preprocess():
    if not ui.require(target=True):
        return
    df, target = S.df_raw, S.target_col
    cfg = dict(S.prep_config or DEFAULT_CONFIG)
    features = [c for c in df.columns if c != target]

    with st.form("prep_form"):
        top = st.columns(2, gap="large")
        with top[0]:
            with theme.card("prep_clean"):
                theme.section_title("copy", "Nettoyage", "Colonnes inutiles, doublons, lignes incomplètes.")
                cfg["drop_columns"] = st.multiselect("Colonnes à exclure (identifiants, noms…)", features, default=cfg["drop_columns"])
                cfg["drop_duplicates"] = st.toggle("Supprimer les doublons", cfg["drop_duplicates"])
                cfg["drop_missing_rows"] = st.toggle("Supprimer les lignes qui ont une valeur manquante", cfg["drop_missing_rows"])
        with top[1]:
            with theme.card("prep_missing"):
                theme.section_title("alert", "Valeurs manquantes", "Remplacer plutôt que supprimer.")
                cfg["num_impute"] = pick("Colonnes numériques", {"aucune": "Aucune", "moyenne": "Moyenne", "mediane": "Médiane", "mode": "Mode"}, cfg["num_impute"])
                cfg["cat_impute"] = pick("Colonnes catégorielles", {"aucune": "Aucune", "mode": "Mode", "inconnu": "« Inconnu »"}, cfg["cat_impute"])
        bottom = st.columns(2, gap="large")
        with bottom[0]:
            with theme.card("prep_outliers"):
                theme.section_title("target", "Valeurs aberrantes", "Détecter les points extrêmes.")
                cfg["outlier_method"] = pick("Méthode", {"aucune": "Aucune", "iqr": "IQR", "zscore": "Z-score"}, cfg["outlier_method"])
                cfg["outlier_threshold"] = st.number_input("Seuil (1,5 pour l'IQR, 3 pour le Z-score)", 0.5, 6.0, float(cfg["outlier_threshold"]), 0.1)
                cfg["outlier_action"] = pick("Traitement", {"plafonner": "Plafonner aux bornes", "supprimer": "Supprimer les lignes"}, cfg["outlier_action"],
                                             help="La suppression ne s'applique qu'au jeu d'entraînement.")
        with bottom[1]:
            with theme.card("prep_transform"):
                theme.section_title("sliders", "Échelle et encodage", "Rendre les variables comparables et numériques.")
                cfg["scaling"] = pick("Mise à l'échelle", {"aucune": "Aucune", "minmax": "Min-Max", "standard": "Z-score"}, cfg["scaling"])
                cfg["encoding"] = pick("Encodage des catégories", {"aucun": "Aucun", "onehot": "One-Hot", "ordinal": "Ordinal"}, cfg["encoding"],
                                       help="L'encodage ordinal suit l'ordre alphabétique.")
        submitted = st.form_submit_button("Appliquer le prétraitement", type="primary", icon=":material/bolt:")

    if submitted:
        try:
            result, log = preview(df, target, cfg)
        except Exception as error:
            ui.invalidate_processing()
            st.error(f"Prétraitement impossible : {error}")
            return
        ui.invalidate_processing()  # l'ancien modèle ne correspond plus
        S.df_processed, S.prep_config, S.prep_log = result, cfg, log
        st.toast("Prétraitement appliqué", icon="✅")

    if S.df_processed is None:
        theme.hint("Choisissez vos options, puis cliquez sur « Appliquer le prétraitement ». Sans option activée, les données restent inchangées.")
        return

    after = S.df_processed
    theme.note("<b>Aperçu calculé sur tout le dataset.</b> À l'entraînement, imputation, bornes, échelle et encodage sont réappris "
               "sur le Train uniquement, pour éviter toute fuite de données vers le Test.")
    with theme.card("prep_result"):
        theme.section_title("check", "Ce qui a été fait")
        theme.log_list(S.prep_log or ["Aucune transformation activée : les données sont inchangées."])
    cols = st.columns(3)
    before_missing, after_missing = int(df.isna().sum().sum()), int(after.isna().sum().sum())
    cols[0].metric("Lignes", theme.fr_int(len(after)), len(after) - len(df), delta_color="off")
    cols[1].metric("Colonnes", theme.fr_int(after.shape[1]), after.shape[1] - df.shape[1], delta_color="off")
    cols[2].metric("Valeurs manquantes", theme.fr_int(after_missing), after_missing - before_missing, delta_color="off")

    tab_view, tab_stats, tab_dist = st.tabs(["Aperçu avant et après", "Statistiques", "Distribution d'une variable"])
    for tab, fn in ((tab_view, lambda d: d.head(15)), (tab_stats, lambda d: d.describe(include="all"))):
        with tab:
            left, right = st.columns(2, gap="large")
            left.write("**Avant**")
            left.dataframe(ui.arrow_safe(fn(df)))
            right.write("**Après**")
            right.dataframe(ui.arrow_safe(fn(after)))
    with tab_dist:
        common = [c for c in split_column_types(df)[0] if c in after.columns and c != target]
        if common:
            var = st.selectbox("Variable à comparer", common)
            ui.plot_hist_compare(df[var], after[var], var)
        else:
            st.info("Aucune variable numérique commune à comparer.")
    st.download_button("Télécharger l'aperçu (CSV)", after.to_csv(index=False), file_name="apercu_pretraite.csv", mime="text/csv")


# =================================================================== 4. CLASSIFICATION
ALGOS = {
    KNN: ("knn", "knn", "Instances", "Classe un point par le vote de ses k plus proches voisins."),
    NB: ("bell", "nb", "Probabiliste", "Calcule des probabilités en supposant les variables indépendantes."),
    C45: ("tree", "c45", "Arbre", "Arbre guidé par le ratio de gain, avec élagage pessimiste."),
    CART: ("split", "cart", "Arbre", "Arbre binaire guidé par l'indice de Gini ou l'entropie."),
}


def pick_algo(name):
    S.algo = name


def hyperparameters(name):
    """Widgets propres à chaque algorithme ; renvoie le dictionnaire de paramètres."""
    left, right = st.columns(2)
    if name == KNN:
        return {"n_neighbors": left.slider("Nombre de voisins (k)", 1, 50, 5, help="Plus k est grand, plus la frontière est lisse."),
                "weights": right.selectbox("Pondération des voisins", ["uniform", "distance"], help="« distance » donne plus de poids aux voisins proches."),
                "metric": left.selectbox("Distance", ["euclidean", "manhattan"])}
    if name == NB:
        exponent = left.slider("Lissage de la variance (10 puissance x)", -12, -1, -9, help="Évite les variances nulles.")
        right.caption("Variante gaussienne : adaptée aux variables numériques.")
        return {"var_smoothing": 10.0 ** exponent}
    limit = left.toggle("Limiter la profondeur", help="Une profondeur limitée réduit le surapprentissage.")
    depth = right.slider("Profondeur maximale", 1, 30, 5, disabled=not limit)
    params = {"max_depth": depth if limit else None,
              "min_samples_leaf": left.slider("Échantillons minimum par feuille", 1, 50, 2)}
    if name == CART:
        params["criterion"] = right.selectbox("Critère de découpe", ["gini", "entropy"])
        params["min_samples_split"] = right.slider("Échantillons minimum pour diviser", 2, 50, 2)
        params["ccp_alpha"] = left.number_input("Élagage (ccp_alpha)", 0.0, 1.0, 0.0, 0.001, format="%.3f", help="Plus il est grand, plus l'arbre est simplifié.")
        params["random_state"] = 42
    else:
        params["prune"] = right.toggle("Élagage pessimiste", True)
        params["confidence"] = right.slider("Facteur de confiance", 0.01, 0.50, 0.25, help="Plus il est bas, plus l'élagage est fort.")
    return params


def preflight(name):
    """Prévient avant l'entraînement des réglages qui le feraient échouer."""
    cfg, msgs = S.prep_config, []
    kept = [c for c in S.df_raw.columns if c != S.target_col and c not in cfg["drop_columns"]]
    sub = S.df_raw[kept]
    if name == KNN and cfg["scaling"] == "aucune":
        msgs.append("KNN est sensible aux échelles : activez une mise à l'échelle à l'étape Prétraitement.")
    if name != C45 and cfg["encoding"] == "aucun" and split_column_types(sub)[1]:
        msgs.append(f"{name} exige des données numériques : activez un encodage à l'étape Prétraitement.")
    if sub.isna().any().any() and cfg["num_impute"] == "aucune" and cfg["cat_impute"] == "aucune" and not cfg["drop_missing_rows"]:
        msgs.append("Des valeurs manquantes subsistent : choisissez une imputation ou la suppression des lignes incomplètes.")
    return msgs


def page_train():
    if not ui.require(processed=True):
        return
    cards = st.columns(4, gap="medium")
    for col, name in zip(cards, MODEL_NAMES):
        ic, slug, tag, desc = ALGOS[name]
        on = S.algo == name
        with col:
            with theme.card(f"algo_{slug}_{'on' if on else 'off'}"):
                theme.algo_card(ic, name, tag, desc)
                st.button("Sélectionné" if on else "Choisir", key=f"pick_{slug}", type="primary" if on else "secondary",
                          icon=":material/check_circle:" if on else None, on_click=pick_algo, args=(name,))
    name = S.algo
    left, right = st.columns([7, 5], gap="large")
    with left:
        with theme.card("hyper"):
            theme.section_title("sliders", f"Réglages de {name}", "Survolez le « ? » d'un réglage pour son effet.")
            params = hyperparameters(name)
    with right:
        with theme.card("split"):
            theme.section_title("database", "Découpage Train / Test", "Le Test sert uniquement à évaluer.")
            train_pct = st.slider("Part d'entraînement (%)", 50, 90, 80, 5)
            theme.split_bar(train_pct, len(S.df_raw))
            c1, c2 = st.columns(2)
            seed = c1.number_input("Graine aléatoire", 0, 10000, 42)
            stratify = c2.toggle("Découpage stratifié", True, help="Garde les mêmes proportions de classes dans Train et Test.")
    for message in preflight(name):
        st.warning(message)

    if st.button("Lancer l'entraînement", key="train_btn", type="primary", icon=":material/rocket_launch:"):
        ui.invalidate_model()
        try:
            with st.spinner("Entraînement en cours…"):
                bundle = train_and_evaluate(S.df_raw, S.target_col, S.prep_config, name, params,
                                            test_size=(100 - train_pct) / 100, seed=int(seed), stratify=stratify)
        except Exception as error:
            st.error(f"Entraînement impossible : {error}")
            return
        S.model, S.metrics, S.label_encoder = bundle, bundle["metrics"], bundle["label_encoder"]
        S.model_id += 1
        S.history.append({"Modèle": name, "Train %": train_pct, "Graine": int(seed), "Stratifié": bundle["stratify"],
                          "Paramètres": str(params), "Accuracy": bundle["metrics"]["accuracy"], "F1 macro": bundle["metrics"]["macro"]["f1"]})
        st.toast("Modèle entraîné", icon="✅")
    if S.model:
        for message in S.model["warnings"]:
            st.warning(message)
        theme.note(f"<b>Modèle actif : {theme.esc(S.model['name'])}.</b> {theme.fr_int(S.model['n_train'])} observations d'entraînement, "
                   f"{theme.fr_int(S.model['n_test'])} de test. Accuracy sur le test : <b>{theme.fr_pct(S.metrics['accuracy'])}</b>.")


# =================================================================== 5. ÉVALUATION
def page_evaluate():
    if not ui.require(model=True):
        return
    bundle, metrics = S.model, S.metrics
    average = st.segmented_control("Moyenne sur les classes", ["macro", "weighted"], default="macro",
                                   format_func={"macro": "Macro", "weighted": "Pondérée"}.get,
                                   help="Macro : chaque classe pèse autant. Pondérée : selon l'effectif de la classe.") or "macro"
    theme.metric_rings([("Accuracy", metrics["accuracy"]), ("Précision", metrics[average]["precision"]),
                        ("Rappel", metrics[average]["recall"]), ("F1-score", metrics[average]["f1"])])
    gap = metrics["train_accuracy"] - metrics["accuracy"]
    if gap > 0.15:
        st.warning(f"Accuracy de {theme.fr_pct(metrics['train_accuracy'])} sur le train contre {theme.fr_pct(metrics['accuracy'])} sur le test : "
                   "le modèle semble sur-apprendre. Limitez la profondeur, augmentez k ou élaguez.")
    else:
        st.caption(f"Accuracy sur le train : {theme.fr_pct(metrics['train_accuracy'])}. Les métriques ci-dessus portent sur le test ({theme.fr_int(bundle['n_test'])} observations).")
    tab_cm, tab_report, tab_tree, tab_compare = st.tabs(["Matrice de confusion", "Rapport par classe", "Arbre de décision", "Comparer les essais"])
    with tab_cm:
        _, center, _ = st.columns([1, 4, 1])
        with center:
            ui.plot_confusion(metrics["confusion_matrix"], [str(c) for c in bundle["label_encoder"].classes_])
    with tab_report:
        rows = {k: v for k, v in metrics["report"].items() if isinstance(v, dict)}
        st.dataframe(pd.DataFrame(rows).T, column_config={
            "precision": st.column_config.ProgressColumn("Précision", min_value=0, max_value=1, format="%.2f"),
            "recall": st.column_config.ProgressColumn("Rappel", min_value=0, max_value=1, format="%.2f"),
            "f1-score": st.column_config.ProgressColumn("F1-score", min_value=0, max_value=1, format="%.2f")})
    with tab_tree:
        ui.show_tree(bundle)
    with tab_compare:
        st.dataframe(pd.DataFrame(S.history), hide_index=True, column_config={
            "Accuracy": st.column_config.ProgressColumn("Accuracy", min_value=0, max_value=1, format="%.3f"),
            "F1 macro": st.column_config.ProgressColumn("F1 macro", min_value=0, max_value=1, format="%.3f")})
        ui.plot_runs(S.history)
        st.caption("Comparez à ratio, graine et stratification identiques. Régler les paramètres d'après le test rend le score optimiste.")


# =================================================================== 6. PRÉDICTION
def page_predict():
    if not ui.require(model=True):
        return
    bundle = S.model
    left, right = st.columns([7, 5], gap="large")
    with left:
        with theme.card("predict_form"):
            theme.section_title("spark", f"Nouvelle observation ({bundle['name']})", "Saisissez les valeurs brutes : le prétraitement est appliqué automatiquement.")
            observation = {}
            with st.form("predict_form"):
                columns = st.columns(2)
                # Formulaire généré dynamiquement à partir des colonnes explicatives
                for i, (feature, info) in enumerate(bundle["schema"].items()):
                    box, key = columns[i % 2], f"pred_{S.model_id}_{i}"
                    if info["type"] == "num":
                        observation[feature] = box.number_input(feature, value=info["default"], format="%.6g", key=key,
                                                                help=f"Intervalle vu à l'entraînement : {info['min']:g} à {info['max']:g}")
                    else:
                        options = info["options"] or [""]
                        observation[feature] = box.selectbox(feature, options, index=options.index(info["default"]), key=key)
                submitted = st.form_submit_button("Prédire", type="primary", icon=":material/auto_awesome:")
        if submitted:
            try:
                label, probas = predict_one(bundle, observation)
            except Exception as error:
                st.error(f"Prédiction impossible : {error}")
                return
            outside = [f for f, i in bundle["schema"].items() if i["type"] == "num" and not i["min"] <= observation[f] <= i["max"]]
            S.last_prediction = {"label": label, "probas": probas, "outside": outside}
    with right:
        result = S.last_prediction
        if result is None:
            theme.prediction_wait()
        else:
            theme.prediction_result(result["label"], result["probas"], S.target_col)
            if result["outside"]:
                st.warning(f"Valeurs hors de l'intervalle d'entraînement : {', '.join(result['outside'])}. La prédiction est moins fiable.")


# =================================================================== NAVIGATION
PAGES = {"Importation": page_import, "Visualisation": page_explore, "Prétraitement": page_preprocess,
         "Classification": page_train, "Évaluation": page_evaluate, "Prédiction": page_predict}


def pager(idx):
    left, _, right = st.columns([2, 5, 2])
    with left:
        if idx > 0:
            st.button("Étape précédente", key="pager_prev", on_click=ui.goto, args=(theme.STEP_NAMES[idx - 1],))
    with right:
        if idx < len(theme.STEP_NAMES) - 1:
            st.button("Étape suivante", key="pager_next", type="primary", on_click=ui.goto, args=(theme.STEP_NAMES[idx + 1],))


def render_sidebar():
    with st.sidebar:
        theme.sidebar_brand()
        theme.sidebar_title("Votre parcours")
        theme.sidebar_nav(S.page, ui.step_status(), ui.goto)
        theme.sidebar_title("Dataset courant")
        theme.sidebar_summary(ui.summary_info())
        st.write("")
        st.button("Tout réinitialiser", key="reset_btn", icon=":material/restart_alt:", on_click=ui.reset_app)


theme.inject_css()
current = S.page if S.page in PAGES else "Importation"
S.page = current
index = theme.STEP_NAMES.index(current)
if current not in S.visited:
    S.visited.append(current)
with st.container(key=f"page_{index}"):  # nouvelle clé à chaque étape : fondu à l'arrivée
    if index > 0:
        theme.page_header(index)
    PAGES[current]()
    if index > 0:
        st.write("")
        pager(index)
render_sidebar()  # affiché en dernier pour refléter l'état à jour (✓ des étapes)
