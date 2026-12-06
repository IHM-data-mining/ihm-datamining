"""
Data import: CSV, Excel (first sheet only) and ARFF files -> pandas DataFrame.

`load_data` accepts either a path on disk or a file-like object (anything
with a `.name` and a `.read()` / `.getvalue()` method, e.g. an uploaded file).
"""

from __future__ import annotations

import io
import os

import numpy as np
import pandas as pd
from scipy.io import arff

SUPPORTED_EXTENSIONS = (".csv", ".xlsx", ".xls", ".arff")

# Tokens that mean "missing value" in the datasets we use ('?' is the ARFF/UCI convention)
MISSING_TOKENS = ["?", "", " ", "NA", "N/A", "na", "n/a", "NaN", "nan", "null", "NULL", "None"]


def get_extension(source) -> str:
    """Return the lower-case extension of a path or an uploaded file."""
    name = source if isinstance(source, (str, os.PathLike)) else getattr(source, "name", "")
    return os.path.splitext(str(name))[1].lower()


def _read_bytes(source) -> bytes:
    """Read the whole content of a path or a file-like object as bytes."""
    if isinstance(source, (str, os.PathLike)):
        with open(source, "rb") as f:
            return f.read()
    if hasattr(source, "getvalue"):          # uploaded file / BytesIO
        return source.getvalue()
    if hasattr(source, "seek"):
        source.seek(0)
    data = source.read()
    return data.encode("utf-8") if isinstance(data, str) else data


def _decode_text(raw: bytes) -> str:
    """Decode bytes, trying UTF-8 first then Latin-1 (common for French files)."""
    for encoding in ("utf-8-sig", "latin-1"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def load_csv(source) -> pd.DataFrame:
    """Read a CSV file. The separator (',', ';', tab...) is detected automatically."""
    text = _decode_text(_read_bytes(source))
    return pd.read_csv(
        io.StringIO(text),
        sep=None,               # auto-detect the separator
        engine="python",
        na_values=MISSING_TOKENS,
        skipinitialspace=True,
    )


def load_excel(source) -> pd.DataFrame:
    """Read the FIRST sheet of an Excel file (the project only supports one sheet)."""
    return pd.read_excel(io.BytesIO(_read_bytes(source)), sheet_name=0, na_values=MISSING_TOKENS)


def load_arff(source) -> pd.DataFrame:
    """
    Read an ARFF file (Weka format).

    scipy returns nominal attributes as bytes (b'yes') and missing nominal
    values as b'?', so we decode them to str and turn '?' into NaN.
    """
    text = _decode_text(_read_bytes(source))
    data, _meta = arff.loadarff(io.StringIO(text))
    df = pd.DataFrame(data)
    for col in df.columns:
        if df[col].dtype == object:
            df[col] = df[col].apply(lambda v: v.decode("utf-8") if isinstance(v, bytes) else v)
            df[col] = df[col].replace("?", np.nan)
    return df


def _clean_loaded(df: pd.DataFrame) -> pd.DataFrame:
    """Small cleanup common to every format: strip column names and text cells."""
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    for col in df.select_dtypes(include=["object", "string"]).columns:   # 'string' = text columns of pandas 3
        df[col] = df[col].apply(lambda v: v.strip() if isinstance(v, str) else v)
        df[col] = df[col].replace(MISSING_TOKENS, np.nan)
    # drop columns / rows that are completely empty (often produced by Excel)
    df = df.dropna(axis=1, how="all").dropna(axis=0, how="all").reset_index(drop=True)
    return df


def load_data(source) -> pd.DataFrame:
    """
    Load a dataset from a CSV, Excel or ARFF file.

    Parameters
    ----------
    source : str | PathLike | file-like
        A path, or a file-like object with a `.name` (e.g. an uploaded file).

    Returns
    -------
    pd.DataFrame

    Raises
    ------
    ValueError if the extension is not supported.
    """
    ext = get_extension(source)
    if ext == ".csv":
        df = load_csv(source)
    elif ext in (".xlsx", ".xls"):
        df = load_excel(source)
    elif ext == ".arff":
        df = load_arff(source)
    else:
        raise ValueError(
            f"Unsupported file format '{ext}'. Supported: {', '.join(SUPPORTED_EXTENSIONS)}"
        )
    return _clean_loaded(df)
