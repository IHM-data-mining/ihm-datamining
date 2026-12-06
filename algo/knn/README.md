# KNN — K plus proches voisins

Module KNN du projet (exigence n° 20). Backend uniquement : aucune interface.

L'algorithme (`classifier.py`, `service.py`) ne dépend que de NumPy. `projet.py` le branche sur le pipeline du projet (`src/`).

## Structure

```
algo/knn/
├── backend/
│   ├── classifier.py   l'algorithme : KNNClassifier, find_best_k
│   ├── service.py      entraînement, choix de k, prédiction, table des voisins
│   └── projet.py       branchement sur le pipeline du projet (PreparedData, évaluation commune)
├── tests/
│   ├── test_classifier.py   l'algorithme (dont la comparaison avec scikit-learn)
│   ├── test_service.py      la façade backend
│   └── test_projet.py       le branchement sur le projet
├── pytest.ini
└── requirements.txt
```

## Installation et tests

Depuis la racine du dépôt (`ihm-datamining`) :

    pip install -r algo/knn/requirements.txt
    cd algo/knn
    python -m pytest

## Contrat du backend

1. **Ce que le backend reçoit**
   - `X` déjà prétraité : numérique, sans valeurs manquantes, mis à l'échelle. Le prétraitement est appris sur le Train, puis appliqué tel quel au Test et aux nouvelles observations.
   - `y` : les classes (texte ou entiers).
   - les paramètres sous forme de dictionnaire `{"k", "metric", "p", "weights"}`. `n_neighbors` est accepté à la place de `k`.
2. **Ce que le backend renvoie** : des objets Python simples (modèle, nombres, dictionnaires, `DataFrame`). Rien n'est affiché.
3. **Données inutilisables** : le backend lève une `ValueError` avec un message en français, prêt à être montré à l'utilisateur. Exemples :
   - « KNN exige des données numériques : encodez ces colonnes (One-Hot de préférence) : ville » ;
   - « Valeurs manquantes à traiter avant KNN : revenu ».

## Backend (`from algo.knn import backend`)

| Fonction | Rôle |
|---|---|
| `train(X_train, y_train, params)` | Crée et entraîne le modèle (KNN mémorise le Train) |
| `k_curve(X_train, y_train, params, k_max=50)` | `{"best_k", "scores": {k: accuracy}}` en validation croisée, sur le Train uniquement |
| `predict_one(model, x)` | `(classe, {classe: probabilité})` pour une observation prétraitée |
| `neighbors_table(model, x, train_raw=None, class_names=None)` | Les k voisins de x : valeurs brutes, classe, distance, poids du vote |
| `check_features(X)` | Vérifie que X est utilisable et explique sinon |
| `KNNClassifier`, `find_best_k` | L'algorithme lui-même (`fit`, `predict`, `predict_proba`, `kneighbors`) |

Le modèle renvoyé par `train` a aussi `.predict(X)` et `.predict_proba(X)` : l'évaluation commune (accuracy, matrice de confusion…) peut l'utiliser comme les autres algorithmes.

## Branchement sur le projet (`from algo.knn.backend import projet as knn`)

Le KNN utilise le même pipeline que les autres algorithmes :

- données : `PreparedData` renvoyé par `src.preprocessing.prepare_train_test` (Train/Test séparés **avant** le prétraitement, paramètres appris sur le Train) ;
- évaluation : `src.evaluation.evaluer`, la même que Naïve Bayes. Les résultats ont la même forme : `metriques`, `matrice_confusion`, `rapport`, `roc`, `figures`… ;
- prédiction : l'utilisateur saisit une observation **brute** ; `data.transform_new` lui applique le prétraitement du Train.

| Fonction | Rôle |
|---|---|
| `avertissements(data)` | Problèmes de mise à l'échelle à signaler (pas de normalisation, attributs encodés en entiers non mis à l'échelle) |
| `k_curve_depuis_data(data, params, k_max=50)` | Choix de k en validation croisée sur le Train |
| `entrainer_depuis_data(data, params)` | Le modèle entraîné |
| `figure_k_curve(scores, best_k, current_k=None)` | Courbe accuracy = f(k) (figure matplotlib) |
| `knn_depuis_data(data, params)` | Entraînement + évaluation sur le Test, plus `params` et `avertissements` |
| `predire(modele, data, ligne)` | `(classe d'origine, probabilités par classe)` pour une observation brute |
| `voisins(modele, data, ligne)` | Les k voisins de l'observation : valeurs brutes du Train, vraie classe, distance, poids |

```python
from algo.knn.backend import projet as knn
from src import preprocessing as pp
from src.evaluation import comparer

# Étape Prétraitement : KNN demande une mise à l'échelle (Min-Max ou Z-score) et de préférence le One-Hot
data = pp.prepare_train_test(df, target, pp.Preprocessor(scaling="minmax", encoding="onehot"))
messages = knn.avertissements(data)              # [] si tout va bien

# Étape Classification
params = {"k": 5, "metric": "euclidean", "weights": "uniform"}
courbe = knn.k_curve_depuis_data(data, params)  # choix de k sur le Train uniquement
fig_k = knn.figure_k_curve(courbe["scores"], courbe["best_k"])
params["k"] = courbe["best_k"]
res = knn.knn_depuis_data(data, params)         # metriques, matrice_confusion, rapport, roc, figures

# Étape Évaluation : comparaison avec les autres algorithmes (même format)
comp = comparer([res, res_nb["gaussian"], res_c45, res_cart])

# Étape Prédiction (attributs attendus : data.preprocessor.input_schema())
classe, probas = knn.predire(res["modele"], data, observation_brute)
table = knn.voisins(res["modele"], data, observation_brute)
```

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

78 tests (`python -m pytest` depuis `algo/knn/`) :

- **Algorithme** :
  - mêmes prédictions **et** mêmes probabilités que `sklearn.neighbors.KNeighborsClassifier` sur Iris, pour k = 1, 3, 5, 7, 9 × 3 distances × 2 pondérations ;
  - distances calculées à la main, pondération, départage des égalités ;
  - `find_best_k` identique à un calcul naïf (un modèle par k).
- **Backend** :
  - messages clairs pour le texte, les booléens, les valeurs manquantes et les infinis ;
  - voisins affichés en valeurs brutes, alignés sur ceux du modèle ;
  - noms de classes, paramètres inconnus.
- **Branchement sur le projet** :
  - même format de résultat que Naïve Bayes, vrais noms de classes, même accuracy que scikit-learn ;
  - prédiction et voisins à partir d'une observation brute, y compris après suppression des outliers ;
  - avertissements de mise à l'échelle, courbe du choix de k.
