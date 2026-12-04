# KNN — K plus proches voisins

Module KNN du projet (exigence n° 20). Il est séparé en deux parties :

- **`backend/`** : les calculs, en Python pur (NumPy). Aucune dépendance à Streamlit.
- **`ui/`** : les composants Streamlit du KNN. Affichage et saisie seulement : chaque calcul est demandé au backend.

Le dossier est indépendant de `prisme_ihm/` : il n'en modifie aucun fichier.

## Structure

```
knn/
├── backend/
│   ├── classifier.py   l'algorithme : KNNClassifier, find_best_k
│   └── service.py      les fonctions appelées par l'interface
├── ui/
│   └── components.py   réglages, recherche du meilleur k, courbe, tableau des voisins
├── demo_app.py         démo autonome : une IHM minimale branchée sur le backend
├── tests/
│   ├── test_classifier.py   l'algorithme (dont la comparaison avec scikit-learn)
│   ├── test_service.py      la façade backend
│   └── test_ui.py           l'interface, exécutée sans navigateur
├── pytest.ini
└── requirements.txt
```

## Installation, tests et démo

Depuis la racine du dépôt :

    pip install -r knn/requirements.txt
    cd knn
    python -m pytest
    cd ..
    streamlit run knn/demo_app.py

## Contrat entre l'interface et le backend

1. **Ce que le backend reçoit**
   - `X` déjà prétraité : numérique, sans valeurs manquantes, mis à l'échelle. Le prétraitement est appris sur le Train, puis appliqué tel quel au Test et aux nouvelles observations.
   - `y` : les classes (texte ou entiers).
   - les paramètres sous forme de dictionnaire `{"k", "metric", "p", "weights"}`. `n_neighbors` est accepté à la place de `k`.
2. **Ce que le backend renvoie** : des objets Python simples (modèle, nombres, dictionnaires, `DataFrame`). L'interface décide de leur affichage.
3. **Données inutilisables** : le backend lève une `ValueError` avec un message en français, que l'interface peut afficher tel quel. Exemples :
   - « KNN exige des données numériques : encodez ces colonnes (One-Hot de préférence) : ville » ;
   - « Valeurs manquantes à traiter avant KNN : revenu ».

## Backend (`from knn import backend`)

| Fonction | Rôle |
|---|---|
| `train(X_train, y_train, params)` | Crée et entraîne le modèle (KNN mémorise le Train) |
| `k_curve(X_train, y_train, params, k_max=50)` | `{"best_k", "scores": {k: accuracy}}` en validation croisée, sur le Train uniquement |
| `predict_one(model, x)` | `(classe, {classe: probabilité})` pour une observation prétraitée |
| `neighbors_table(model, x, train_raw=None, class_names=None)` | Les k voisins de x : valeurs brutes, classe, distance, poids du vote |
| `check_features(X)` | Vérifie que X est utilisable et explique sinon |
| `KNNClassifier`, `find_best_k` | L'algorithme lui-même (`fit`, `predict`, `predict_proba`, `kneighbors`) |

Le modèle renvoyé par `train` a aussi `.predict(X)` et `.predict_proba(X)` : l'évaluation commune (accuracy, matrice de confusion…) peut l'utiliser comme les autres algorithmes.

## Interface (`from knn import ui`)

| Composant | Rôle |
|---|---|
| `ui.settings(key="knn")` | Curseur k, pondération, distance, champ p si Minkowski. Renvoie `params`. |
| `ui.k_search(params, get_train_data, signature)` | Bouton « Trouver le meilleur k » et courbe. Le curseur k est placé sur le meilleur k. La courbe est signalée périmée si un réglage change. |
| `ui.plot_k_curve(scores, best_k, current_k)` | La courbe seule |
| `ui.neighbors(table)` | Tableau des voisins qui ont voté |

- `get_train_data` est une fonction qui renvoie `(X_train, y_train)` prétraités. Elle n'est appelée qu'au clic.
- Les composants utilisent les éléments Streamlit standard. L'IHM principale peut les placer dans ses propres cartes et les habiller à sa façon.

## Exemple : brancher le KNN dans l'IHM principale

```python
from knn import backend, ui

# Étape Classification
params = ui.settings()
ui.k_search(params, lambda: (X_train, y_train), signature=(dataset_id, prep_config, seed))
model = backend.train(X_train, y_train, params)

# Étape Prédiction
x = preprocessor.transform(observation_brute)   # même prétraitement que le Train
label, probas = backend.predict_one(model, x)
ui.neighbors(backend.neighbors_table(model, x, train_raw=X_train_brut, class_names=classes))
```

`demo_app.py` montre ce branchement complet sur Iris, Vin et Cancer du sein.

## Paramètres

| Paramètre | Valeurs | Défaut | Effet |
|---|---|---|---|
| `k` | entier ≥ 1 | 5 | Petit k : sensible au bruit. Grand k : frontières trop lisses. |
| `metric` | `euclidean`, `manhattan`, `minkowski` | `euclidean` | Distance utilisée |
| `p` | réel ≥ 1 | 2 | Puissance de Minkowski (p = 1 : Manhattan, p = 2 : euclidienne) |
| `weights` | `uniform`, `distance` | `uniform` | `distance` : chaque voisin vote avec un poids 1 / distance |

## Fonctionnement de l'algorithme

1. **`fit`** : KNN est paresseux, il mémorise simplement le Train (après vérification des données).
2. **`predict`**, pour chaque observation :
   - distance à toutes les observations du Train :
     - euclidienne √Σ(xᵢ − yᵢ)²,
     - Manhattan Σ|xᵢ − yᵢ|,
     - Minkowski (Σ|xᵢ − yᵢ|ᵖ)^(1/p) ;
   - tri des distances et conservation des k plus proches ;
   - vote :
     - `uniform` : 1 voix par voisin ;
     - `distance` : 1 / distance par voisin. Un voisin identique (distance 0) l'emporte seul.
3. **Égalité de vote** : la classe dont les voisins sont les plus proches au total, puis, si l'égalité persiste, la classe du voisin le plus proche.
4. **`predict_proba`** : voix de chaque classe divisées par le total des voix.

**Complexité :** `fit` en O(1) ; `predict` en O(n · d) par observation (n lignes du Train, d attributs).

## Choix de k

- Validation croisée stratifiée à 5 plis, **sur le Train uniquement** : le Test n'est jamais utilisé pour choisir k (pas de fuite de données).
- Les distances de chaque point ne sont calculées et triées qu'une fois : tester k = 1 … 50 coûte à peine plus cher que tester un seul k.
- En cas d'égalité, le plus petit k est retenu.

## Validation

74 tests (`python -m pytest` depuis `knn/`) :

- **Algorithme** :
  - mêmes prédictions **et** mêmes probabilités que `sklearn.neighbors.KNeighborsClassifier` sur Iris, pour k = 1, 3, 5, 7, 9 × 3 distances × 2 pondérations ;
  - distances calculées à la main, pondération, départage des égalités ;
  - `find_best_k` identique à un calcul naïf (un modèle par k).
- **Backend** :
  - messages clairs pour le texte, les booléens, les valeurs manquantes et les infinis ;
  - voisins affichés en valeurs brutes, alignés sur ceux du modèle ;
  - noms de classes, paramètres inconnus.
- **Interface** (démo exécutée par `streamlit.testing`) :
  - valeurs par défaut, champ p pour Minkowski ;
  - la recherche du meilleur k déplace le curseur, et la courbe devient périmée quand un réglage change ;
  - la prédiction affiche les k voisins.
