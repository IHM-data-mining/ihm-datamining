"""
Data exploration (TP1 - Part 1, steps 1, 2, 3, 4, 5, 7).

Every function returns a DataFrame / dict / matplotlib Figure so the
interface can display it directly (st.dataframe, st.metric, st.pyplot).
Nothing here modifies the dataset.
"""

from __future__ import annotations

import io

import matplotlib

matplotlib.use("Agg")  # no GUI backend needed inside Streamlit
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


# --------------------------------------------------------------------------
# Column types
# --------------------------------------------------------------------------
def get_numeric_columns(df: pd.DataFrame, exclude_binary: bool = False, exclude=None) -> list[str]:
    """
    Numeric columns of the dataset.

    exclude_binary=True removes 0/1 columns: the TP warns that they must NOT be
    treated as quantitative (their IQR is often 1 or 0, which gives absurd
    outlier detections).
    """
    exclude = set(exclude or [])
    cols = [c for c in df.select_dtypes(include=[np.number]).columns if c not in exclude]
    if exclude_binary:
        cols = [c for c in cols if not is_binary(df[c])]
    return cols


def get_categorical_columns(df: pd.DataFrame, exclude=None) -> list[str]:
    """Text / category / boolean columns."""
    exclude = set(exclude or [])
    return [
        c
        for c in df.select_dtypes(include=["object", "category", "string", "bool"]).columns
        if c not in exclude
    ]


def is_binary(series: pd.Series) -> bool:
    """True if the column only contains 0 and 1 (ignoring missing values)."""
    values = set(pd.unique(series.dropna()))
    return len(values) > 0 and values.issubset({0, 1, 0.0, 1.0, True, False})


# --------------------------------------------------------------------------
# Step 1 - Overview
# --------------------------------------------------------------------------
def dataset_overview(df: pd.DataFrame) -> dict:
    """Main figures of the dataset (for st.metric)."""
    return {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "numeric_columns": len(get_numeric_columns(df)),
        "categorical_columns": len(get_categorical_columns(df)),
        "missing_values": int(df.isna().sum().sum()),
        "missing_percent": round(100 * df.isna().sum().sum() / max(df.size, 1), 2),
        "duplicated_rows": int(df.duplicated().sum()),
        "memory_kb": round(df.memory_usage(deep=True).sum() / 1024, 1),
    }


def columns_info(df: pd.DataFrame) -> pd.DataFrame:
    """Equivalent of df.info(): type, non-null count, missing, unique values per column."""
    return pd.DataFrame(
        {
            "type": df.dtypes.astype(str),
            "non_null": df.notna().sum(),
            "missing": df.isna().sum(),
            "missing_%": (100 * df.isna().mean()).round(2),
            "unique": df.nunique(),
        }
    )


def info_text(df: pd.DataFrame) -> str:
    """Raw text of df.info() (useful in an st.code / st.text block)."""
    buf = io.StringIO()
    df.info(buf=buf)
    return buf.getvalue()


def describe_all(df: pd.DataFrame) -> pd.DataFrame:
    """df.describe(include='all').T : numeric stats + unique/top/freq for categories."""
    return df.describe(include="all").T


# --------------------------------------------------------------------------
# Steps 2 & 3 - Missing values and duplicates
# --------------------------------------------------------------------------
def missing_summary(df: pd.DataFrame, only_missing: bool = True) -> pd.DataFrame:
    """Number and percentage of missing values per attribute."""
    out = pd.DataFrame({"missing": df.isna().sum(), "missing_%": (100 * df.isna().mean()).round(2)})
    if only_missing:
        out = out[out["missing"] > 0]
    return out.sort_values("missing", ascending=False)


def duplicated_rows(df: pd.DataFrame) -> pd.DataFrame:
    """All rows that appear more than once (every copy is shown)."""
    return df[df.duplicated(keep=False)]


# --------------------------------------------------------------------------
# Step 4 - Categorical attributes
# --------------------------------------------------------------------------
def categorical_distribution(df: pd.DataFrame, col: str) -> pd.DataFrame:
    """Value counts (with missing) and frequency of one categorical attribute."""
    counts = df[col].value_counts(dropna=False)
    return pd.DataFrame({"count": counts, "frequency_%": (100 * counts / len(df)).round(2)})


def suspicious_categories(df: pd.DataFrame, col: str) -> dict[str, list]:
    """
    Groups of values that are probably the same category written differently
    ('Male', 'male ', 'MALE'). Key = normalised form, value = raw spellings.
    """
    groups: dict[str, set] = {}
    for v in df[col].dropna().unique():
        key = str(v).strip().lower()
        groups.setdefault(key, set()).add(v)
    return {k: sorted(map(str, v)) for k, v in groups.items() if len(v) > 1}


# --------------------------------------------------------------------------
# Step 5 - Five values, IQR, outliers
# --------------------------------------------------------------------------
def five_values(df: pd.DataFrame, cols=None) -> pd.DataFrame:
    """min, Q1, median, Q3, max of each numeric attribute (+ IQR)."""
    cols = cols if cols is not None else get_numeric_columns(df)
    if not cols:
        return pd.DataFrame(columns=["min", "Q1", "median", "Q3", "max", "IQR"])
    out = df[cols].describe().T[["min", "25%", "50%", "75%", "max"]]
    out.columns = ["min", "Q1", "median", "Q3", "max"]
    out["IQR"] = out["Q3"] - out["Q1"]
    return out


def outliers_summary(df: pd.DataFrame, cols=None, k: float = 1.5) -> pd.DataFrame:
    """
    IQR method: bounds [Q1 - k*IQR, Q3 + k*IQR] and number of values outside.
    Binary columns are excluded by default (see TP warning).
    """
    cols = cols if cols is not None else get_numeric_columns(df, exclude_binary=True)
    rows = []
    for c in cols:
        q1, q3 = df[c].quantile(0.25), df[c].quantile(0.75)
        iqr = q3 - q1
        low, high = q1 - k * iqr, q3 + k * iqr
        n_low = int((df[c] < low).sum())
        n_high = int((df[c] > high).sum())
        rows.append(
            {
                "column": c,
                "Q1": q1,
                "Q3": q3,
                "IQR": iqr,
                "lower_bound": low,
                "upper_bound": high,
                "below": n_low,
                "above": n_high,
                "outliers": n_low + n_high,
                "outliers_%": round(100 * (n_low + n_high) / max(df[c].notna().sum(), 1), 2),
            }
        )
    return pd.DataFrame(rows).set_index("column") if rows else pd.DataFrame()


# --------------------------------------------------------------------------
# Step 7 - Correlation
# --------------------------------------------------------------------------
def correlation_matrix(df: pd.DataFrame, method: str = "pearson") -> pd.DataFrame:
    return df.select_dtypes(include=[np.number]).corr(method=method)


def high_correlation_pairs(df: pd.DataFrame, threshold: float = 0.8, exclude=None) -> pd.DataFrame:
    """Pairs of attributes with |correlation| >= threshold (candidates for removal)."""
    corr = correlation_matrix(df.drop(columns=list(exclude or []), errors="ignore"))
    pairs = []
    cols = corr.columns
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            r = corr.iloc[i, j]
            if pd.notna(r) and abs(r) >= threshold:
                pairs.append({"attribute_1": cols[i], "attribute_2": cols[j], "correlation": round(r, 3)})
    return pd.DataFrame(pairs, columns=["attribute_1", "attribute_2", "correlation"]).sort_values(
        "correlation", key=abs, ascending=False, ignore_index=True
    )


# --------------------------------------------------------------------------
# Plots (return a Figure -> st.pyplot(fig))
# --------------------------------------------------------------------------
def _grid(n: int, ncols: int = 3, size: float = 4.0):
    nrows = max(1, int(np.ceil(n / ncols)))
    ncols = min(ncols, max(n, 1))
    fig, axes = plt.subplots(nrows, ncols, figsize=(size * ncols, size * 0.8 * nrows), squeeze=False)
    axes = axes.ravel()
    for ax in axes[n:]:
        ax.set_visible(False)
    return fig, axes


def plot_histograms(df: pd.DataFrame, cols=None, bins: int = 30, ncols: int = 3):
    cols = cols if cols is not None else get_numeric_columns(df)
    fig, axes = _grid(len(cols), ncols)
    for ax, c in zip(axes, cols):
        sns.histplot(df[c].dropna(), bins=bins, kde=True, ax=ax)
        ax.set_title(c)
        ax.set_xlabel("")
    fig.tight_layout()
    return fig


def plot_boxplots(df: pd.DataFrame, cols=None, ncols: int = 4):
    """One box plot per numeric attribute (binary columns excluded by default)."""
    cols = cols if cols is not None else get_numeric_columns(df, exclude_binary=True)
    fig, axes = _grid(len(cols), ncols, size=3.5)
    for ax, c in zip(axes, cols):
        sns.boxplot(y=df[c], ax=ax)
        ax.set_title(c)
        ax.set_ylabel("")
    fig.tight_layout()
    return fig


def plot_before_after_boxplot(before: pd.Series, after: pd.Series, title: str = ""):
    """Side-by-side box plots of one attribute before and after a treatment."""
    fig, ax = plt.subplots(figsize=(6, 4))
    data = pd.DataFrame({"before": before.reset_index(drop=True), "after": after.reset_index(drop=True)})
    sns.boxplot(data=data, ax=ax)
    ax.set_title(title)
    fig.tight_layout()
    return fig


def plot_correlation_heatmap(df: pd.DataFrame, annot: bool = True):
    corr = correlation_matrix(df)
    n = len(corr)
    fig, ax = plt.subplots(figsize=(max(6, 0.7 * n), max(5, 0.6 * n)))
    sns.heatmap(corr, annot=annot and n <= 20, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1, ax=ax)
    ax.set_title("Matrice de corrélation")
    fig.tight_layout()
    return fig


def plot_categorical_distribution(df: pd.DataFrame, col: str, top: int = 20):
    counts = df[col].astype("object").fillna("<missing>").value_counts().head(top)
    fig, ax = plt.subplots(figsize=(7, max(3, 0.35 * len(counts))))
    sns.barplot(x=counts.values, y=counts.index.astype(str), ax=ax, orient="h")
    ax.set_title(f"Distribution de {col}")
    ax.set_xlabel("count")
    fig.tight_layout()
    return fig


def plot_missing(df: pd.DataFrame):
    miss = df.isna().sum()
    miss = miss[miss > 0].sort_values()
    fig, ax = plt.subplots(figsize=(7, max(2.5, 0.35 * len(miss))))
    if miss.empty:
        ax.text(0.5, 0.5, "Aucune valeur manquante", ha="center", va="center")
        ax.axis("off")
    else:
        ax.barh(miss.index.astype(str), miss.values)
        ax.set_xlabel("valeurs manquantes")
    fig.tight_layout()
    return fig


def compare_scales(before: pd.DataFrame, after: pd.DataFrame, cols) -> pd.DataFrame:
    """Mean / std / min / max of the columns before and after normalisation."""
    def stats(d):
        return d[cols].agg(["mean", "std", "min", "max"]).T

    return pd.concat({"before": stats(before), "after": stats(after)}, axis=1).round(4)
