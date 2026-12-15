"""Describes a dataset. The profile drives the Overview tab and the LLM prompts."""
import re

import pandas as pd
from pandas.api import types

ID_NAME = re.compile(r"(^|[\s_\-])(id|ids|uuid|guid|code|number|no|key|sku|zip|phone|postcode|pincode)$", re.IGNORECASE)
TIME_PART = re.compile(r"(^|[\s_\-])(year|quarter|month|week|weekday|day)$", re.IGNORECASE)  # 2024 is a label, not an amount
CAMEL_CASE_ID = re.compile(r"[a-z](Id|ID)$")


def profile_dataset(df: pd.DataFrame) -> dict:
    identifiers = [c for c in df.columns if _looks_like_id(df[c], c)]
    dates = [c for c in df.columns if types.is_datetime64_any_dtype(df[c])]
    booleans = [c for c in df.columns if types.is_bool_dtype(df[c])]
    numeric = [c for c in df.columns
               if types.is_numeric_dtype(df[c]) and c not in identifiers + booleans
               and not (TIME_PART.search(c) and types.is_integer_dtype(df[c]))]
    categorical = [c for c in df.columns if c not in numeric + dates + identifiers]

    return {
        "rows": len(df),
        "columns": len(df.columns),
        "numeric": numeric,
        "categorical": categorical,
        "dates": dates,
        "identifiers": identifiers,
        "missing_total": int(df.isna().sum().sum()),
        "missing_by_column": {c: int(n) for c, n in df.isna().sum().items() if n},
        "duplicates": int(df.duplicated().sum()),
        "date_ranges": {c: f"{df[c].min():%Y-%m-%d} to {df[c].max():%Y-%m-%d}" for c in dates if df[c].notna().any()},
    }


def _looks_like_id(series: pd.Series, name: str) -> bool:
    """IDs are labels. Averaging or correlating them would be meaningless."""
    if types.is_float_dtype(series) and not (series.dropna() % 1 == 0).all():
        return False
    if types.is_datetime64_any_dtype(series) or types.is_bool_dtype(series):
        return False
    return bool(ID_NAME.search(name) or CAMEL_CASE_ID.search(name))


def column_table(df: pd.DataFrame, profile: dict) -> pd.DataFrame:
    """One row per column, for display."""
    role = {}
    for label, key in [("Numerical", "numeric"), ("Categorical", "categorical"), ("Date", "dates"), ("Identifier", "identifiers")]:
        role.update({c: label for c in profile[key]})
    return pd.DataFrame({
        "Column": df.columns,
        "Type": [role[c] for c in df.columns],
        "Missing": [int(df[c].isna().sum()) for c in df.columns],
        "Missing %": [round(df[c].isna().mean() * 100, 1) for c in df.columns],
        "Unique values": [int(df[c].nunique()) for c in df.columns],
        "Example": [str(df[c].dropna().iloc[0]).removesuffix(" 00:00:00")[:60] if df[c].notna().any() else "" for c in df.columns],
    })


def describe_for_llm(df: pd.DataFrame, profile: dict, max_columns: int = 60) -> str:
    """Compact schema text. Only a few example values leave the machine, never the full dataset."""
    lines = [f"{profile['rows']} rows, {profile['columns']} columns, {profile['duplicates']} exact duplicate rows."]
    for column in list(df.columns)[:max_columns]:
        series = df[column]
        missing = f", {int(series.isna().sum())} missing" if series.isna().any() else ""
        if column in profile["dates"]:
            detail = f"date, {profile['date_ranges'].get(column, 'no values')}"
        elif column in profile["numeric"]:
            detail = f"number, min {series.min():g}, mean {series.mean():g}, max {series.max():g}"
        else:
            kind = "identifier" if column in profile["identifiers"] else "category"
            examples = ", ".join(str(v)[:40] for v in series.dropna().value_counts().index[:8 if kind == "category" else 2])
            detail = f"{kind}, {series.nunique()} unique, e.g. {examples}"
        lines.append(f'- "{column}": {detail}{missing}')
    if len(df.columns) > max_columns:
        lines.append(f"(+{len(df.columns) - max_columns} more columns not listed)")
    return "\n".join(lines)
