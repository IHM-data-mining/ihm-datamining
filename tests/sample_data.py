"""
Generates a small "dirty" classification dataset that exercises every
preprocessing step: missing values (numeric + categorical), duplicates,
inconsistent category spellings, outliers, a binary 0/1 column, an ordinal
attribute, and a categorical target.

Run directly to (re)create the demo files in data/:
    python -m tests.sample_data
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd


def make_dirty_dataset(n: int = 200, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    age = rng.integers(18, 80, n).astype(float)
    income = rng.normal(3000, 800, n).round(2)
    weight = rng.normal(70, 12, n).round(1)
    smoker = rng.integers(0, 2, n)                          # binary 0/1
    sex = rng.choice(["Male", "Female"], n)
    city = rng.choice(["Alger", "Oran", "Constantine"], n)
    level = rng.choice(["Low", "Medium", "High"], n)        # ordinal
    risk = np.where((age > 50) & (smoker == 1), "high",
                    np.where(weight > 80, "medium", "low"))

    df = pd.DataFrame({
        "age": age, "income": income, "weight": weight, "smoker": smoker,
        "sex": sex, "city": city, "level": level, "risk": risk,
    })

    # outliers
    df.loc[[3, 17, 42], "income"] = [25000, 31000, -5000]
    df.loc[[8, 99], "weight"] = [250, 5]
    # inconsistent spellings
    df.loc[[5, 6], "sex"] = ["male ", "MALE"]
    df.loc[[11], "city"] = [" oran"]
    # missing values
    df.loc[rng.choice(n, 15, replace=False), "age"] = np.nan
    df.loc[rng.choice(n, 10, replace=False), "income"] = np.nan
    df.loc[rng.choice(n, 8, replace=False), "city"] = np.nan
    df.loc[[20], "risk"] = np.nan                            # missing target
    # duplicates
    df = pd.concat([df, df.iloc[[0, 1, 2, 3]]], ignore_index=True)
    return df


def write_arff(df: pd.DataFrame, path: str, relation: str = "dirty") -> None:
    """Minimal ARFF writer (numeric + nominal attributes, '?' for missing)."""
    lines = [f"@relation {relation}", ""]
    for c in df.columns:
        if pd.api.types.is_numeric_dtype(df[c]):
            lines.append(f"@attribute {c} numeric")
        else:
            cats = sorted(df[c].dropna().astype(str).unique())
            lines.append(f"@attribute {c} {{{','.join(repr(x) for x in cats)}}}")
    lines += ["", "@data"]
    for _, row in df.iterrows():
        vals = []
        for c in df.columns:
            v = row[c]
            if pd.isna(v):
                vals.append("?")
            elif pd.api.types.is_numeric_dtype(df[c]):
                vals.append(str(v))
            else:
                vals.append(repr(str(v)))
        lines.append(",".join(vals))
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def write_all(folder: str) -> dict[str, str]:
    os.makedirs(folder, exist_ok=True)
    df = make_dirty_dataset()
    paths = {
        "csv": os.path.join(folder, "sample_dirty.csv"),
        "xlsx": os.path.join(folder, "sample_dirty.xlsx"),
        "arff": os.path.join(folder, "sample_dirty.arff"),
    }
    df.to_csv(paths["csv"], index=False, sep=";")
    df.to_excel(paths["xlsx"], index=False)
    write_arff(df, paths["arff"])
    return paths


if __name__ == "__main__":
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for fmt, p in write_all(os.path.join(root, "data")).items():
        print(fmt, "->", p)
