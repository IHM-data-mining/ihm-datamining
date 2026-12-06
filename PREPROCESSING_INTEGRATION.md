# Preprocessing module – integration guide

Backend for requirements **1 (import)**, **2 (visualisation)** and **3 (preprocessing)**,
plus the Train/Test data handed to the classification part and the transformation
of new rows for **6 (prediction)**. Backend only: every function returns a
DataFrame, a dict or a matplotlib Figure; nothing is displayed.

```
src/data_loader.py     load_data(file)            CSV / Excel (1st sheet) / ARFF
src/exploration.py     tables + plots              (does not modify the data)
src/preprocessing.py   cleaning, techniques, Preprocessor, prepare_train_test
src/evaluation.py      evaluer / comparer: same metrics and figures for every algorithm
algo/naivep/Naiv.py    Naïve Bayes (CategoricalNB + GaussianNB)
algo/knn/              KNN (algo/knn/backend/projet.py plugs it into this pipeline)
tests/                 python -m pytest tests -q   (33 tests)
data/sample_dirty.*    demo dataset with every kind of problem, in the 3 formats
```

Dependencies: `pandas numpy scipy scikit-learn matplotlib seaborn openpyxl`.

---

## 1. Import

```python
from src.data_loader import load_data

df = load_data("data/sample_dirty.csv")    # a path, or a file-like object with a .name
```
CSV separator is auto-detected, `?` / empty cells become NaN, ARFF nominal values are decoded to text.

## 2. Visualisation / exploration

```python
from src import exploration as ex

ex.dataset_overview(df)          # dict: rows, columns, missing, duplicated_rows...
ex.columns_info(df)              # type, non_null, missing, unique per column
ex.describe_all(df)              # describe(include="all").T
ex.missing_summary(df)           # missing count / % per attribute
ex.duplicated_rows(df)
ex.categorical_distribution(df, col)   ex.suspicious_categories(df, col)
ex.five_values(df)               # min, Q1, median, Q3, max, IQR
ex.outliers_summary(df)          # IQR bounds + number of outliers per column
ex.correlation_matrix(df)        ex.high_correlation_pairs(df, 0.8)

# figures (matplotlib Figure)
ex.plot_histograms(df)  ex.plot_boxplots(df)  ex.plot_correlation_heatmap(df)
ex.plot_missing(df)     ex.plot_categorical_distribution(df, col)
ex.plot_before_after_boxplot(before_series, after_series, title)
ex.compare_scales(df_before, df_after, cols)   # normalisation before/after
```

## 3. Preprocessing

### 3a. Cleaning of the whole dataset (safe before the split – no learned parameter)

```python
from src import preprocessing as pp

df = pp.convert_column_type(df, col, "numeric")      # 'numeric'|'int'|'float'|'category'|'datetime'
df = pp.drop_duplicates(df)
df = pp.drop_columns(df, cols)                       # ids, correlated attributes...
df = pp.clean_categorical_values(df, cols)           # 'Male', ' male' -> 'male'
df = pp.replace_values(df, col, {"M": "male"})
df = pp.drop_rows_with_missing(df, cols)
pp.columns_with_too_many_missing(df, 0.5)
```

### 3b. Showing one technique on the whole dataset

```python
pp.impute_missing(df, num_strategy="median"|"mean", cat_strategy="most_frequent")
pp.treat_outliers(df, cols, method="cap"|"remove", k=1.5)
pp.encode_categorical(df, cols, method="onehot"|"label", orders={"level": ["Low","Medium","High"]})
pp.scale_columns(df, cols, method="standard"|"minmax")
```
These are fine to **show** the effect of a technique, but the data given to the
classifiers must come from 3c (otherwise Test statistics leak into training).

### 3c. Final preparation for classification (leakage-free)

```python
prep = pp.Preprocessor(
    num_strategy="median",          # 'median' | 'mean'
    cat_strategy="most_frequent",
    encoding="onehot",              # 'onehot' | 'label'
    ordinal_orders={},              # {col: [ordered categories]} -> ordinal encoding
    outliers="cap",                 # 'none' | 'cap' | 'remove' (remove = Train rows only)
    scaling="standard",             # 'none' | 'standard' | 'minmax'
)
data = pp.prepare_train_test(df, target="class", preprocessor=prep,
                             test_size=0.2, random_state=42, stratify=True)

data.notes                          # warnings (list of strings)
data.preprocessor.describe_steps()  # list of strings
data.preprocessor.summary()         # dict of tables: imputation / outliers / encoding / scaling
```
Order inside: drop rows without target → split 80/20 → **fit on Train** (impute → IQR → encode → scale)
→ **transform Test** with the same parameters → target label-encoded.

## 4–5. What the classification part uses

```python
model.fit(data.X_train, data.y_train)       # all columns numeric, no NaN
y_pred = model.predict(data.X_test)
data.class_names                            # for the confusion matrix labels
data.decode(y_pred)                         # back to original class names
data.X_train.columns                        # feature names (for tree plots)
```
Every algorithm is evaluated by the same function, so results have the same shape and can be compared:
```python
from src.evaluation import evaluer, comparer
res = evaluer("CART", model, data.X_test, data.y_test, data.class_names)   # metriques, matrice_confusion, rapport, roc, figures
comp = comparer([res_knn, res_nb, res_c45, res_cart])                      # tableau, meilleur (F1), figure
```
Already plugged in: Naïve Bayes (`algo/naivep/Naiv.py`) and KNN (`algo/knn/backend/projet.py`).

Tip: trees (C4.5/CART) don't need scaling; KNN does. Use `scaling="none"` for trees if you
want the tree thresholds to be in the original units.

## 6. Prediction of a new row

```python
data.preprocessor.input_schema()   # raw attributes expected: name, type, min/max or options, default
row = {"age": 60, "sex": "Female ", "city": "ORAN"}   # raw values, fields may be missing
x = data.transform_new(row)        # same imputation/encoding/scaling as Train
data.decode(model.predict(x))[0]   # predicted class, original name
```
Missing fields are imputed, unknown categories are handled, text numbers are converted,
and spelling variants of a known category ('Female ', 'ORAN') are matched.
