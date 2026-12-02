# Prisme : IHM de prétraitement et de classification

## Lancement (Python 3.10 ou plus récent)
    python -m venv .venv
    # Windows : .venv\Scripts\activate      Linux/macOS : source .venv/bin/activate
    pip install -r requirements.txt
    streamlit run app.py

Streamlit 1.42 ou plus est nécessaire (conteneurs à clé, contrôles segmentés, icônes Material).
Les polices (Bricolage Grotesque, Instrument Sans) viennent de Google Fonts : sans connexion, des polices système les remplacent.

## Architecture
| Fichier | Rôle | Qui le modifie |
|---|---|---|
| app.py | Les 6 pages et la navigation | IHM |
| ui_theme.py | Identité visuelle : CSS, icônes SVG, composants HTML | IHM |
| ui_components.py | st.session_state, garde-fous, graphiques | IHM |
| io_loader.py | Lecture CSV / Excel / ARFF, jeux de démonstration | import |
| preprocessing.py | Prétraitement (TP1) | TP1 |
| models.py, c45.py | Entraînement, évaluation, C4.5 | classification |
| .streamlit/config.toml | Thème de base (couleurs, mode barre d'outils) | IHM |

## Où brancher le travail de l'équipe
- Prétraitement : remplacer le contenu de `clean_rows`, `Preprocessor` (`fit_transform`, `transform`) et `preview` dans preprocessing.py, en gardant les signatures. Les options affichées à l'étape 3 viennent de `DEFAULT_CONFIG` : en ajouter une demande une ligne dans `page_preprocess`.
- Algorithmes : `create_model` dans models.py doit renvoyer un objet avec `.fit(X, y)` et `.predict(X)`. Un nouvel algorithme s'ajoute à `MODEL_NAMES`, à `ALGOS` et à `hyperparameters` dans app.py.
- Évaluation : `evaluate` doit garder les clés du dictionnaire renvoyé.

## Flux de données
df_raw -> clean_rows -> découpage Train/Test -> fit sur Train -> transform sur Test -> modèle.
`df_processed` ne sert qu'à l'aperçu de l'étape 3. Une nouvelle observation passe par le même préprocesseur.

## Personnaliser l'apparence
Les couleurs des classes sont dans `SPECTRUM` (ui_theme.py) ; elles servent aux barres, aux graphiques et aux probabilités.
Les autres couleurs sont les variables `:root` du CSS, au début de `_CSS`.
