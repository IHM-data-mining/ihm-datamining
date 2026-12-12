"""
Data preprocessing (TP1 + TP1 Suite).

The module is organised in three layers:

A. Dataset-level cleaning (no learned parameter -> safe BEFORE the split)
   fix types, drop duplicates, drop columns, clean category spellings,
   drop rows whose target is missing.

B. Building blocks with an explicit "fit" (learn) / "apply" (reuse) split
   imputation, IQR outliers, encoding, scaling.
   Each technique also has a one-call helper (`impute_missing`,
   `encode_categorical`, ...) that the interface buttons can use to SHOW the
   effect of a technique on the whole dataset.

C. `Preprocessor` + `prepare_train_test`
   The leakage-free pipeline used before classification:
       split Train/Test  ->  fit on Train  ->  transform Train and Test
   The fitted Preprocessor is reused to transform the new rows typed by the
   user in the prediction page.

Data leakage reminder (TP1 Suite, Part 3): every parameter (median, mode,
categories, IQR bounds, mean/std, min/max) is learned on Train ONLY and then
re-applied, unchanged, on Test and on new data.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, StandardScaler

from .exploration import get_categorical_columns, get_numeric_columns, is_binary

NUMERIC_STRATEGIES = ("median", "mean", "constant")
CATEGORICAL_STRATEGIES = ("most_frequent", "constant")
ENCODING_METHODS = ("onehot", "label", "ordinal")
OUTLIER_METHODS = ("none", "cap", "remove")
SCALING_METHODS = ("none", "standard", "minmax")


# ==========================================================================
# A. Dataset-level cleaning (no parameter learned from the data)
# ==========================================================================
def convert_column_type(df: pd.DataFrame, col: str, to: str) -> pd.DataFrame:
    """
    Fix the type of one attribute.
    to = 'numeric' | 'int' | 'float' | 'category' | 'datetime'
    Values that cannot be converted become NaN (then handled as missing).
    """
    df = df.copy()
    if to in ("numeric", "float", "int") and not pd.api.types.is_numeric_dtype(df[col]):
        texte = df[col].astype("str").str.replace(" ", "", regex=False).str.replace(" ", "", regex=False)
        texte = texte.str.replace(r"[^0-9,.\-]", "", regex=True)          # retire guillemets, unités (DA, %)
        texte = texte.where(texte.str.contains(".", regex=False),            # "12,5" -> "12.5"
        texte.str.replace(",", ".", regex=False))
        df[col] = texte.str.replace(",", "", regex=False)                    # "1,200.50" -> "1200.50"
    if to in ("numeric", "float"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    elif to == "int":
        df[col] = pd.to_numeric(df[col], errors="coerce").round().astype("Int64")
    elif to == "category":
        df[col] = df[col].apply(lambda v: v if pd.isna(v) else str(v)).astype("object")
    elif to == "datetime":
        df[col] = pd.to_datetime(df[col], errors="coerce")
    else:
        raise ValueError(f"Unknown type '{to}'")
    return df


def drop_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Remove identical rows (keep the first occurrence)."""
    return df.drop_duplicates().reset_index(drop=True)


def drop_columns(df: pd.DataFrame, cols) -> pd.DataFrame:
    """Remove attributes (identifiers, highly correlated, too many missing...)."""
    return df.drop(columns=list(cols), errors="ignore")


def columns_with_too_many_missing(df: pd.DataFrame, threshold: float = 0.5) -> list[str]:
    """Attributes whose missing rate is >= threshold (0.5 = 50 %)."""
    return df.columns[df.isna().mean() >= threshold].tolist()


def drop_rows_with_missing(df: pd.DataFrame, cols=None) -> pd.DataFrame:
    """Delete the rows that have a missing value (in `cols`, or anywhere)."""
    return df.dropna(subset=list(cols) if cols else None).reset_index(drop=True)


def drop_missing_target(df: pd.DataFrame, target: str) -> pd.DataFrame:
    """Rows without a class label cannot be used for supervised learning."""
    return df.dropna(subset=[target]).reset_index(drop=True)


def clean_categorical_values(df: pd.DataFrame, cols=None, lowercase: bool = True) -> pd.DataFrame:
    """
    Harmonise spellings of categories: strip spaces, collapse inner spaces and
    (optionally) lower-case. 'Male', ' male', 'MALE' -> 'male'.
    """
    df = df.copy()
    cols = cols if cols is not None else get_categorical_columns(df)
    for c in cols:
        def _clean(v):
            if pd.isna(v):
                return v
            s = " ".join(str(v).split())
            return s.lower() if lowercase else s

        df[c] = df[c].apply(_clean)
    return df


def replace_values(df: pd.DataFrame, col: str, mapping: dict) -> pd.DataFrame:
    """Replace specific values of one attribute, e.g. {'M': 'male', 'F': 'female'}."""
    df = df.copy()
    df[col] = df[col].replace(mapping)
    return df

def mark_impossible_as_missing(df: pd.DataFrame, col: str, vmin, vmax):
    """Replace impossible values (outside [vmin, vmax]) by missing values.
    The bounds come from common sense (e.g. an age between 0 and 120),
    not from the data, so this can be done before the Train/Test split."""
    df = df.copy()
    hors = ((df[col] < vmin) | (df[col] > vmax)).fillna(False)
    df.loc[hors, col] = None
    return df, int(hors.sum())
# ==========================================================================
# B1. Missing values
# ==========================================================================
def compute_fill_values(df: pd.DataFrame, cols, strategy: str = "median", fill_value=None) -> dict:
    """
    FIT step of imputation: learn the replacement value of each column.
      numeric     : 'median' (robust to outliers) | 'mean' | 'constant'
      categorical : 'most_frequent' (mode)        | 'constant'
    """
    values = {}
    for c in cols:
        s = df[c]
        if strategy == "median":
            v = s.median()
        elif strategy == "mean":
            v = s.mean()
        elif strategy == "most_frequent":
            mode = s.mode(dropna=True)
            v = mode.iloc[0] if not mode.empty else None
        elif strategy == "constant":
            v = fill_value
        else:
            raise ValueError(f"Unknown imputation strategy '{strategy}'")
        if v is None or (isinstance(v, float) and np.isnan(v)):
            # column entirely empty in the learning set: neutral fallback
            v = 0 if pd.api.types.is_numeric_dtype(s) else "missing"
        if pd.api.types.is_integer_dtype(s) and v is not None:
            v = int(round(v))   # colonne entière : la médiane peut valoir x.5
        values[c] = v
    return values


def apply_fill(df: pd.DataFrame, fill_values: dict) -> pd.DataFrame:
    """APPLY step of imputation: replace NaN with the values learned by `compute_fill_values`."""
    df = df.copy()
    for c, v in fill_values.items():
        if c in df.columns:
            df[c] = df[c].fillna(v)
    return df


def impute_missing(
    df: pd.DataFrame,
    num_cols=None,
    cat_cols=None,
    num_strategy: str = "median",
    cat_strategy: str = "most_frequent",
) -> pd.DataFrame:
    """One-call helper: impute numeric and categorical attributes of `df`."""
    num_cols = num_cols if num_cols is not None else get_numeric_columns(df)
    cat_cols = cat_cols if cat_cols is not None else get_categorical_columns(df)
    values = {
        **compute_fill_values(df, num_cols, num_strategy),
        **compute_fill_values(df, cat_cols, cat_strategy),
    }
    return apply_fill(df, values)


# ==========================================================================
# B2. Outliers (IQR method)
# ==========================================================================
def iqr_bounds(df: pd.DataFrame, cols, k: float = 1.5, skip_zero_iqr: bool = True) -> dict:
    """
    FIT step: bounds [Q1 - k*IQR, Q3 + k*IQR] of each column.

    Columns with IQR = 0 (e.g. an attribute that is 0 for most rows) are
    skipped: capping them would replace every non-zero value by 0.
    """
    bounds = {}
    for c in cols:
        q1, q3 = df[c].quantile(0.25), df[c].quantile(0.75)
        iqr = q3 - q1
        if pd.isna(iqr) or (skip_zero_iqr and iqr == 0):
            continue
        bounds[c] = (float(q1 - k * iqr), float(q3 + k * iqr))
    return bounds


def outlier_mask(df: pd.DataFrame, bounds: dict) -> pd.Series:
    """True for the rows that have at least one value outside the bounds."""
    mask = pd.Series(False, index=df.index)
    for c, (low, high) in bounds.items():
        if c in df.columns:
            mask |= (df[c] < low) | (df[c] > high)
    return mask


def cap_outliers(df: pd.DataFrame, bounds: dict) -> pd.DataFrame:
    """APPLY step (capping / plafonnement): clip values to the bounds, rows are kept."""
    df = df.copy()
    for c, (low, high) in bounds.items():
        if c in df.columns:
            df[c] = df[c].clip(lower=low, upper=high)
    return df


def remove_outliers(df: pd.DataFrame, bounds: dict) -> pd.DataFrame:
    """APPLY step (suppression): drop rows with a value outside the bounds."""
    return df[~outlier_mask(df, bounds)].reset_index(drop=True)


def treat_outliers(df: pd.DataFrame, cols=None, method: str = "cap", k: float = 1.5) -> pd.DataFrame:
    """One-call helper. Binary 0/1 columns are excluded by default (TP warning)."""
    cols = cols if cols is not None else get_numeric_columns(df, exclude_binary=True)
    bounds = iqr_bounds(df, cols, k)
    if method == "cap":
        return cap_outliers(df, bounds)
    if method == "remove":
        return remove_outliers(df, bounds)
    if method == "none":
        return df.copy()
    raise ValueError(f"Unknown outlier method '{method}'")


# ==========================================================================
# B3. Encoding of categorical attributes
# ==========================================================================
def _as_str(v):
    return v if pd.isna(v) else str(v)


def fit_encoding(
    df: pd.DataFrame,
    cols,
    method: str = "onehot",
    orders: dict | None = None,
    drop_first: bool = False,
) -> dict:
    """
    FIT step: learn the categories of each column.

    method  : 'onehot'  -> one 0/1 column per category (nominal attributes)
              'label'   -> one integer per category, alphabetical order
              'ordinal' -> integers that follow the order given in `orders`
    orders  : {column: [low, medium, high]} - columns listed here are always
              encoded as ordinal, whatever `method` is.
    """
    orders = orders or {}
    spec = {}
    for c in cols:
        cats = sorted({_as_str(v) for v in df[c].dropna()})
        if c in orders:
            order = [str(v) for v in orders[c]]
            spec[c] = {"method": "ordinal", "categories": order}
        elif method == "onehot":
            spec[c] = {"method": "onehot", "categories": cats[1:] if drop_first and len(cats) > 1 else cats,
                       "dropped": cats[0] if drop_first and len(cats) > 1 else None}
        elif method in ("label", "ordinal"):
            spec[c] = {"method": "label", "categories": cats}
        else:
            raise ValueError(f"Unknown encoding method '{method}'")
    return spec


def apply_encoding(df: pd.DataFrame, spec: dict) -> pd.DataFrame:
    """
    APPLY step: encode with the categories learned by `fit_encoding`.
    Unknown categories (absent from Train): one-hot -> all zeros,
    label/ordinal -> -1.
    """
    df = df.copy()
    for c, s in spec.items():
        if c not in df.columns:
            continue
        values = df[c].apply(_as_str)
        if s["method"] == "onehot":
            new_cols = {f"{c}_{cat}": (values == cat).astype(int) for cat in s["categories"]}
            pos = df.columns.get_loc(c)
            df = df.drop(columns=[c])
            for i, (name, col) in enumerate(new_cols.items()):
                df.insert(pos + i, name, col.values)
        else:  # label / ordinal
            mapping = {cat: i for i, cat in enumerate(s["categories"])}
            df[c] = values.map(mapping).fillna(-1).astype(int)
    return df


def encode_categorical(df: pd.DataFrame, cols=None, method: str = "onehot", orders=None,
                       drop_first: bool = False) -> pd.DataFrame:
    """One-call helper: encode the categorical attributes of `df`."""
    cols = cols if cols is not None else get_categorical_columns(df)
    return apply_encoding(df, fit_encoding(df, cols, method, orders, drop_first))


# ==========================================================================
# B4. Normalisation
# ==========================================================================
def fit_scaler(df: pd.DataFrame, cols, method: str = "standard"):
    """
    FIT step: learn mean/std (Z-score) or min/max (Min-Max) of each column.
      'standard' : (x - mean) / std  -> mean 0, std 1   (general case, moderate outliers)
      'minmax'   : (x - min)/(max - min) -> [0, 1]     (bounded data, no outliers)
    """
    if method == "standard":
        scaler = StandardScaler()
    elif method == "minmax":
        scaler = MinMaxScaler()
    else:
        raise ValueError(f"Unknown scaling method '{method}'")
    cols = list(cols)
    if cols:
        scaler.fit(df[cols].astype(float))
    return scaler


def apply_scaler(df: pd.DataFrame, scaler, cols) -> pd.DataFrame:
    """APPLY step: transform the columns with an already fitted scaler."""
    df = df.copy()
    cols = list(cols)
    if cols:
        df[cols] = scaler.transform(df[cols].astype(float))
    return df


def scale_columns(df: pd.DataFrame, cols=None, method: str = "standard") -> pd.DataFrame:
    """One-call helper. Binary 0/1 columns are left untouched by default."""
    cols = cols if cols is not None else get_numeric_columns(df, exclude_binary=True)
    if method == "none":
        return df.copy()
    return apply_scaler(df, fit_scaler(df, cols, method), cols)


# ==========================================================================
# C. Leakage-free pipeline
# ==========================================================================
class Preprocessor:
    """
    Learns every preprocessing parameter on the TRAINING set, then applies the
    same parameters to any other data (test set, new rows to predict).

        prep = Preprocessor(num_strategy="median", encoding="onehot",
                            outliers="cap", scaling="standard")
        X_train_p = prep.fit_transform(X_train)   # learn + transform
        X_test_p  = prep.transform(X_test)        # reuse what was learned
        x_new_p   = prep.transform(new_row_df)    # prediction page

    Order of operations (each step is learned on the output of the previous one):
        1. imputation      numeric: median/mean, categorical: mode
        2. outliers (IQR)  bounds on continuous numeric columns, then capping
                           ('remove' only drops TRAIN rows, see fit_transform)
        3. encoding        one-hot / label / ordinal
        4. scaling         Z-score / Min-Max on continuous numeric columns
    """

    def __init__(
        self,
        num_strategy: str = "median",
        cat_strategy: str = "most_frequent",
        encoding: str = "onehot",
        ordinal_orders: dict | None = None,
        drop_first: bool = False,
        outliers: str = "cap",
        outlier_cols: list | None = None,
        iqr_k: float = 1.5,
        scaling: str = "standard",
        scale_cols: list | None = None,
    ):
        if num_strategy not in NUMERIC_STRATEGIES:
            raise ValueError(f"num_strategy must be one of {NUMERIC_STRATEGIES}")
        if cat_strategy not in CATEGORICAL_STRATEGIES:
            raise ValueError(f"cat_strategy must be one of {CATEGORICAL_STRATEGIES}")
        if encoding not in ENCODING_METHODS:
            raise ValueError(f"encoding must be one of {ENCODING_METHODS}")
        if outliers not in OUTLIER_METHODS:
            raise ValueError(f"outliers must be one of {OUTLIER_METHODS}")
        if scaling not in SCALING_METHODS:
            raise ValueError(f"scaling must be one of {SCALING_METHODS}")
        self.num_strategy = num_strategy
        self.cat_strategy = cat_strategy
        self.encoding = encoding
        self.ordinal_orders = ordinal_orders or {}
        self.drop_first = drop_first
        self.outliers = outliers
        self.outlier_cols = outlier_cols
        self.iqr_k = iqr_k
        self.scaling = scaling
        self.scale_cols = scale_cols
        self.is_fitted = False

    # ---------------------------------------------------------------- helpers
    @staticmethod
    def _prepare_types(X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        for c in X.select_dtypes(include=["bool"]).columns:
            X[c] = X[c].astype(int)
        return X

    def _coerce_input(self, X: pd.DataFrame) -> pd.DataFrame:
        """Align new data on the training columns and types (missing column -> NaN)."""
        X = self._prepare_types(X)
        missing = [c for c in self.input_columns_ if c not in X.columns]
        for c in missing:
            X[c] = np.nan
        X = X[self.input_columns_]
        for c in self.num_cols_:
            X[c] = pd.to_numeric(X[c], errors="coerce")
        known = {f["name"]: f["options"] for f in self._schema_ if f["type"] == "categorical"}
        for c in self.cat_cols_:
            # 'Female ', 'FEMALE' -> 'female' when only the spelling differs from a Train category
            lookup = {" ".join(o.split()).lower(): o for o in known.get(c, [])}

            def _match(v, lookup=lookup):
                if pd.isna(v):
                    return v
                s = str(v)
                return lookup.get(" ".join(s.split()).lower(), s)

            X[c] = X[c].apply(_match).astype("object")
        return X

    # -------------------------------------------------------------------- fit
    def fit(self, X: pd.DataFrame, y=None) -> "Preprocessor":
        self.fit_transform(X)
        return self

    def fit_transform(self, X: pd.DataFrame, y=None):
        """
        Learn the parameters on X (the TRAINING set) and return X transformed.
        If y is given, returns (X_transformed, y_aligned): with outliers='remove'
        the removed training rows are also removed from y.
        """
        X = self._prepare_types(X)
        self.input_columns_ = list(X.columns)
        self.num_cols_ = get_numeric_columns(X)
        self.cat_cols_ = get_categorical_columns(X)
        self.binary_cols_ = [c for c in self.num_cols_ if is_binary(X[c])]
        self.continuous_cols_ = [c for c in self.num_cols_ if c not in self.binary_cols_]
        self.warnings_ = []
        for c in self.cat_cols_:
            X[c] = X[c].apply(_as_str).astype("object")
            n = X[c].nunique()
            if n > 20 and self.encoding == "onehot" and c not in self.ordinal_orders:
                self.warnings_.append(
                    f"'{c}' has {n} categories: one-hot will create {n} columns "
                    f"(is it an identifier? consider dropping it)."
                )

        # 1. imputation
        self.fill_values_ = {
            **compute_fill_values(X, self.num_cols_, self.num_strategy),
            **compute_fill_values(X, self.cat_cols_, self.cat_strategy),
        }
        self._build_schema(X)           # raw values, used by the prediction form
        X = apply_fill(X, self.fill_values_)

        # 2. outliers
        out_cols = self.outlier_cols if self.outlier_cols is not None else self.continuous_cols_
        out_cols = [c for c in out_cols if c in self.continuous_cols_]
        self.outlier_bounds_ = iqr_bounds(X, out_cols, self.iqr_k) if self.outliers != "none" else {}
        self.n_outliers_train_ = int(outlier_mask(X, self.outlier_bounds_).sum())
        self.removed_rows_ = 0
        keep = pd.Series(True, index=X.index)
        if self.outliers == "cap":
            X = cap_outliers(X, self.outlier_bounds_)
        elif self.outliers == "remove":
            keep = ~outlier_mask(X, self.outlier_bounds_)
            self.removed_rows_ = int((~keep).sum())
            X = X[keep]
        self.train_kept_ = keep.to_numpy()   # rows of the training set that were kept

        # 3. encoding
        self.encoding_spec_ = fit_encoding(
            X, self.cat_cols_, self.encoding, self.ordinal_orders, self.drop_first
        )
        X = apply_encoding(X, self.encoding_spec_)

        # 4. scaling
        sc_cols = self.scale_cols if self.scale_cols is not None else self.continuous_cols_
        self.scaled_cols_ = [c for c in sc_cols if c in X.columns] if self.scaling != "none" else []
        self.scaler_ = fit_scaler(X, self.scaled_cols_, self.scaling) if self.scaled_cols_ else None
        if self.scaler_ is not None:
            X = apply_scaler(X, self.scaler_, self.scaled_cols_)

        self.feature_names_out_ = list(X.columns)
        self.is_fitted = True
        X = X.reset_index(drop=True)
        if y is None:
            return X
        y = pd.Series(y).reset_index(drop=True)[keep.reset_index(drop=True).values].reset_index(drop=True)
        return X, y

    # -------------------------------------------------------------- transform
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Apply the parameters learned on Train to other data (test / new rows).
        No row is ever removed here: every test row and every new input must
        get a prediction. With outliers='cap' the Train bounds are used.
        """
        if not self.is_fitted:
            raise RuntimeError("Preprocessor is not fitted: call fit_transform(X_train) first.")
        X = self._coerce_input(X)
        X = apply_fill(X, self.fill_values_)
        if self.outliers == "cap":
            X = cap_outliers(X, self.outlier_bounds_)
        X = apply_encoding(X, self.encoding_spec_)
        if self.scaler_ is not None:
            X = apply_scaler(X, self.scaler_, self.scaled_cols_)
        return X.reindex(columns=self.feature_names_out_, fill_value=0).reset_index(drop=True)

    # ---------------------------------------------------------- introspection
    def summary(self) -> dict[str, pd.DataFrame]:
        """Learned parameters, as tables the interface can display."""
        if not self.is_fitted:
            return {}
        out = {
            "imputation": pd.DataFrame(
                {
                    "strategy": [self.num_strategy if c in self.num_cols_ else self.cat_strategy
                                 for c in self.fill_values_],
                    "value_learned_on_train": [str(v) for v in self.fill_values_.values()],
                },
                index=list(self.fill_values_.keys()),
            ),
            "outliers": pd.DataFrame(self.outlier_bounds_, index=["lower_bound", "upper_bound"]).T,
            "encoding": pd.DataFrame(
                {
                    "method": [s["method"] for s in self.encoding_spec_.values()],
                    "categories": [", ".join(s["categories"]) for s in self.encoding_spec_.values()],
                },
                index=list(self.encoding_spec_.keys()),
            ),
        }
        if self.scaler_ is not None:
            if self.scaling == "standard":
                params = {"mean": self.scaler_.mean_, "std": self.scaler_.scale_}
            else:
                params = {"min": self.scaler_.data_min_, "max": self.scaler_.data_max_}
            out["scaling"] = pd.DataFrame(params, index=self.scaled_cols_)
        else:
            out["scaling"] = pd.DataFrame()
        return out

    def describe_steps(self) -> list[str]:
        """Human-readable list of what the pipeline does (for the interface)."""
        steps = [
            f"Imputation: numeric -> {self.num_strategy}, categorical -> {self.cat_strategy}",
        ]
        if self.outliers == "cap":
            steps.append(f"Outliers: IQR capping (k={self.iqr_k}) on {len(self.outlier_bounds_)} column(s)")
        elif self.outliers == "remove":
            steps.append(f"Outliers: IQR removal on Train only ({self.removed_rows_} row(s) removed)")
        else:
            steps.append("Outliers: no treatment")
        if self.cat_cols_:
            steps.append(f"Encoding: {self.encoding} on {len(self.cat_cols_)} column(s)"
                         + (f", ordinal for {list(self.ordinal_orders)}" if self.ordinal_orders else ""))
        steps.append(f"Scaling: {self.scaling} on {len(self.scaled_cols_)} column(s)")
        return steps

    def input_schema(self) -> list[dict]:
        """
        Description of the RAW input attributes, to build the prediction form:
          numeric     -> {'name', 'type': 'numeric', 'min', 'max', 'default'}
          categorical -> {'name', 'type': 'categorical', 'options', 'default'}
        """
        if not self.is_fitted:
            raise RuntimeError("Preprocessor is not fitted.")
        return [dict(field) for field in self._schema_]

    def _build_schema(self, X_raw: pd.DataFrame):
        schema = []
        for c in self.input_columns_:
            if c in self.num_cols_:
                s = pd.to_numeric(X_raw[c], errors="coerce")
                schema.append({
                    "name": c, "type": "numeric",
                    "min": float(s.min()) if s.notna().any() else 0.0,
                    "max": float(s.max()) if s.notna().any() else 0.0,
                    "default": float(self.fill_values_[c]),
                    "integer": bool((s.dropna() % 1 == 0).all()) if s.notna().any() else False,
                })
            else:
                options = sorted({_as_str(v) for v in X_raw[c].dropna()})
                schema.append({"name": c, "type": "categorical", "options": options,
                               "default": str(self.fill_values_[c])})
        self._schema_ = schema


# ==========================================================================
# Train / Test split + full pipeline
# ==========================================================================
@dataclass
class PreparedData:
    """Everything the classification part needs."""
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    preprocessor: Preprocessor
    target: str
    label_encoder: LabelEncoder | None = None
    X_train_raw: pd.DataFrame | None = None     # before preprocessing (for display), aligned with X_train
    X_test_raw: pd.DataFrame | None = None
    notes: list[str] = field(default_factory=list)

    @property
    def class_names(self) -> list[str]:
        if self.label_encoder is not None:
            return [str(c) for c in self.label_encoder.classes_]
        return sorted(map(str, pd.unique(self.y_train)))

    def decode(self, y_pred):
        """Encoded predictions -> original class labels."""
        if self.label_encoder is None:
            return np.asarray(y_pred)
        return self.label_encoder.inverse_transform(np.asarray(y_pred).astype(int))

    def transform_new(self, rows) -> pd.DataFrame:
        """Preprocess new user input (dict, list of dicts or DataFrame) for model.predict."""
        if isinstance(rows, dict):
            rows = pd.DataFrame([rows])
        elif not isinstance(rows, pd.DataFrame):
            rows = pd.DataFrame(rows)
        return self.preprocessor.transform(rows)


def prepare_train_test(
    df: pd.DataFrame,
    target: str,
    preprocessor: Preprocessor | None = None,
    test_size: float = 0.2,
    random_state: int = 42,
    stratify: bool = True,
    encode_target: bool = True,
) -> PreparedData:
    """
    Leakage-free preparation (TP1 Suite, Parts 2 and 3):

        1. drop rows without target
        2. X / y separation
        3. Train/Test split (80/20 by default, stratified on the class)
        4. preprocessor.fit_transform(X_train)   <- parameters learned on Train only
        5. preprocessor.transform(X_test)        <- same parameters reused on Test
        6. target encoded with LabelEncoder (the target is the only attribute
           where label encoding is appropriate)

    Dataset-level cleaning (types, duplicates, dropped columns) must be done
    on `df` BEFORE calling this function.
    """
    if target not in df.columns:
        raise ValueError(f"Target column '{target}' not found")
    preprocessor = preprocessor or Preprocessor()
    notes = []

    n_before = len(df)
    df = drop_missing_target(df, target)
    if len(df) < n_before:
        notes.append(f"{n_before - len(df)} row(s) without target removed.")

    X = df.drop(columns=[target])
    y = df[target]
    if y.dtype == object:
        y = y.apply(_as_str)

    strat = None
    if stratify:
        counts = y.value_counts()
        if counts.min() >= 2 and y.nunique() < len(y) * test_size:
            strat = y
        else:
            notes.append("Stratification disabled (a class has fewer than 2 examples "
                         "or the target looks continuous).")

    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=strat
    )
    X_train_raw = X_train_raw.reset_index(drop=True)
    X_test_raw = X_test_raw.reset_index(drop=True)
    y_train = y_train.reset_index(drop=True)
    y_test = y_test.reset_index(drop=True)

    X_train, y_train = preprocessor.fit_transform(X_train_raw, y_train)
    X_test = preprocessor.transform(X_test_raw)
    notes.extend(preprocessor.warnings_)
    if preprocessor.removed_rows_:
        notes.append(f"{preprocessor.removed_rows_} outlier row(s) removed from Train (Test untouched).")
        # keep the raw Train rows aligned with X_train (row i of one = row i of the other)
        X_train_raw = X_train_raw[preprocessor.train_kept_].reset_index(drop=True)

    label_encoder = None
    if encode_target:
        label_encoder = LabelEncoder()
        # Fitting on the list of class NAMES of the whole target is not leakage:
        # no statistic is learned, it only maps 'yes'/'no' -> 1/0. It avoids a
        # crash when a rare class only appears in Test.
        label_encoder.fit(pd.concat([y_train, y_test]))
        y_train = pd.Series(label_encoder.transform(y_train), name=target)
        y_test = pd.Series(label_encoder.transform(y_test), name=target)

    return PreparedData(
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        preprocessor=preprocessor,
        target=target,
        label_encoder=label_encoder,
        X_train_raw=X_train_raw,
        X_test_raw=X_test_raw,
        notes=notes,
    )
