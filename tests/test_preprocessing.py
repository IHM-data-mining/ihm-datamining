"""Run with:  python -m pytest tests -q"""

import io

import matplotlib.figure
import numpy as np
import pandas as pd
import pytest

from src import exploration as ex
from src import preprocessing as pp
from src.data_loader import load_data
from tests.sample_data import make_dirty_dataset, write_all


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    return write_all(str(tmp_path_factory.mktemp("data")))


@pytest.fixture
def df():
    return make_dirty_dataset()


# ------------------------------------------------------------------ loading
@pytest.mark.parametrize("fmt", ["csv", "xlsx", "arff"])
def test_load_all_formats(files, fmt):
    d = load_data(files[fmt])
    ref = make_dirty_dataset()
    assert d.shape == (204, 8)
    assert d.isna().sum().to_dict() == ref.isna().sum().to_dict()   # '?' in ARFF -> NaN
    assert pd.api.types.is_numeric_dtype(d["income"])
    # text column: 'object' with pandas 2, 'str' with pandas 3
    assert pd.api.types.is_string_dtype(d["sex"]) and isinstance(d["sex"].dropna().iloc[0], str)


def test_load_uploaded_file_object(files):
    class Upload(io.BytesIO):                    # mimics an uploaded file object
        name = "my_file.csv"
    with open(files["csv"], "rb") as f:
        d = load_data(Upload(f.read()))
    assert d.shape == (204, 8)


def test_unsupported_format():
    with pytest.raises(ValueError):
        load_data("file.json")


# -------------------------------------------------------------- exploration
def test_exploration(df):
    ov = ex.dataset_overview(df)
    assert ov["duplicated_rows"] == 4
    assert "smoker" not in ex.get_numeric_columns(df, exclude_binary=True)
    assert set(ex.five_values(df).columns) == {"min", "Q1", "median", "Q3", "max", "IQR"}
    out = ex.outliers_summary(df)
    assert out.loc["income", "outliers"] >= 3
    assert "male" in ex.suspicious_categories(df, "sex")
    for fig in (ex.plot_histograms(df), ex.plot_boxplots(df),
                ex.plot_correlation_heatmap(df), ex.plot_missing(df),
                ex.plot_categorical_distribution(df, "city")):
        assert isinstance(fig, matplotlib.figure.Figure)


# ---------------------------------------------------- individual techniques
def test_cleaning_steps(df):
    d = pp.drop_duplicates(df)
    assert d.duplicated().sum() == 0 and len(d) == 200
    d = pp.clean_categorical_values(d, ["sex", "city"])
    assert set(d["sex"].unique()) == {"male", "female"}
    assert set(d["city"].dropna().unique()) == {"alger", "oran", "constantine"}
    d = pp.drop_missing_target(d, "risk")
    assert d["risk"].isna().sum() == 0


def test_imputation(df):
    d = pp.impute_missing(df, num_strategy="median")
    assert d.isna().sum().sum() == 0
    assert d.loc[df["age"].isna(), "age"].nunique() == 1
    assert d.loc[df["age"].isna(), "age"].iloc[0] == df["age"].median()


def test_outliers(df):
    capped = pp.treat_outliers(df, method="cap")
    b = pp.iqr_bounds(df, ["income"])["income"]
    assert capped["income"].max() <= b[1] and capped["income"].min() >= b[0]
    assert len(capped) == len(df)
    removed = pp.treat_outliers(df, method="remove")
    assert len(removed) < len(df)
    assert set(capped["smoker"].unique()) == {0, 1}            # binary untouched


def test_encoding(df):
    d = pp.encode_categorical(df, ["sex", "city"], method="onehot")
    assert "sex" not in d and "sex_Male" in d
    d = pp.encode_categorical(df, ["level"], orders={"level": ["Low", "Medium", "High"]})
    assert d.groupby(df["level"])["level"].first().to_dict() == {"Low": 0, "Medium": 1, "High": 2}


def test_scaling(df):
    d = pp.impute_missing(df)
    z = pp.scale_columns(d, ["age", "income"], "standard")
    assert abs(z["age"].mean()) < 1e-9 and abs(z["age"].std(ddof=0) - 1) < 1e-9
    m = pp.scale_columns(d, ["age"], "minmax")
    assert m["age"].min() == 0 and m["age"].max() == 1


# --------------------------------------------------- leakage-free pipeline
def _clean(df):
    d = pp.drop_duplicates(df)
    return pp.clean_categorical_values(d, ["sex", "city"])


@pytest.mark.parametrize("encoding", ["onehot", "label"])
@pytest.mark.parametrize("outliers", ["none", "cap", "remove"])
@pytest.mark.parametrize("scaling", ["none", "standard", "minmax"])
def test_pipeline_combinations(df, encoding, outliers, scaling):
    prep = pp.Preprocessor(encoding=encoding, outliers=outliers, scaling=scaling,
                           ordinal_orders={"level": ["Low", "Medium", "High"]})
    data = pp.prepare_train_test(_clean(df), "risk", prep)
    assert data.X_train.isna().sum().sum() == 0
    assert data.X_test.isna().sum().sum() == 0
    assert list(data.X_train.columns) == list(data.X_test.columns)
    assert len(data.X_train) == len(data.y_train)
    assert len(data.X_test) == len(data.X_test_raw)                # test rows never removed
    assert data.X_train.select_dtypes(exclude=[np.number]).empty    # all numeric for the models


def test_no_leakage(df):
    """Parameters must come from Train only."""
    prep = pp.Preprocessor(outliers="none", scaling="standard")
    data = pp.prepare_train_test(_clean(df), "risk", prep)
    tr = data.X_train_raw
    assert prep.fill_values_["age"] == tr["age"].median()
    filled = tr["age"].fillna(tr["age"].median())
    assert np.isclose(prep.scaler_.mean_[prep.scaled_cols_.index("age")], filled.mean())
    # standardised Train has mean 0, Test does not exactly
    assert abs(data.X_train["age"].mean()) < 1e-9


def test_split_proportions(df):
    data = pp.prepare_train_test(_clean(df), "risk", pp.Preprocessor(outliers="none"))
    total = len(data.X_train) + len(data.X_test)
    assert total == 199                       # 200 unique rows - 1 missing target
    assert abs(len(data.X_test) / total - 0.2) < 0.01
    assert set(data.class_names) == {"high", "low", "medium"}


def test_predict_new_row(df):
    from sklearn.neighbors import KNeighborsClassifier

    data = pp.prepare_train_test(_clean(df), "risk")
    model = KNeighborsClassifier(3).fit(data.X_train, data.y_train)
    schema = data.preprocessor.input_schema()
    assert {f["name"] for f in schema} == set(df.columns) - {"risk"}
    sex_field = next(f for f in schema if f["name"] == "sex")
    assert sex_field["type"] == "categorical" and sex_field["options"] == ["female", "male"]

    # values as a user would type them (strings, missing field, unseen category)
    row = {"age": "60", "income": 2800, "weight": 75, "smoker": 1,
           "sex": "male", "city": "Tlemcen"}
    x = data.transform_new(row)
    assert list(x.columns) == list(data.X_train.columns)
    assert x.isna().sum().sum() == 0
    pred = data.decode(model.predict(x))
    assert pred[0] in data.class_names


def test_summary_tables(df):
    data = pp.prepare_train_test(_clean(df), "risk")
    s = data.preprocessor.summary()
    assert {"imputation", "outliers", "encoding", "scaling"} <= set(s)
    assert "income" in s["outliers"].index
    assert len(data.preprocessor.describe_steps()) >= 3
