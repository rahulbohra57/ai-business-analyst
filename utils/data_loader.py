"""Reads CSV / Excel uploads and gives every column a sensible data type."""
import io
import re
import warnings

import pandas as pd

MIN_PARSE_RATE = 0.95  # convert a text column only if at least 95% of its values fit
DATE_LIKE = re.compile(r"\d{1,4}[-/.]\d{1,2}(?:[-/.]\d{1,4})?|[A-Za-z]{3,9}[ ,.-]+\d{2,4}|\d{1,2}[ -][A-Za-z]{3,9}")


class DataLoadError(Exception):
    """A problem with the uploaded file that we can explain to the user."""


def list_excel_sheets(content: bytes) -> list[str]:
    try:
        with pd.ExcelFile(io.BytesIO(content), engine="openpyxl") as book:
            return [str(name) for name in book.sheet_names]
    except Exception as error:
        raise DataLoadError("This Excel file could not be opened. It may be corrupted or password protected.") from error


def load_dataset(content: bytes, filename: str, sheet: str | None = None) -> tuple[pd.DataFrame, list[str]]:
    """Return the cleaned DataFrame and notes describing every automatic conversion."""
    if not content:
        raise DataLoadError("The uploaded file is empty.")

    name = filename.lower()
    if name.endswith(".csv"):
        df = _read_csv(content)
    elif name.endswith(".xlsx"):
        sheets = list_excel_sheets(content)
        df = pd.read_excel(io.BytesIO(content), sheet_name=sheet or sheets[0], engine="openpyxl")
    else:
        raise DataLoadError("Unsupported file type. Please upload a .csv or .xlsx file.")

    df = df.dropna(how="all").dropna(axis=1, how="all").reset_index(drop=True)
    if df.empty:
        raise DataLoadError("The file contains no data rows.")

    df.columns = _clean_column_names(df.columns)
    return _convert_types(df)


def _read_csv(content: bytes) -> pd.DataFrame:
    for encoding in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            text = content.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    # Pick the delimiter that appears most in the header line.
    header = next((line for line in text.splitlines() if line.strip()), "")
    delimiter = max([",", ";", "\t", "|"], key=header.count)
    try:
        return pd.read_csv(io.StringIO(text), sep=delimiter)
    except Exception as error:
        raise DataLoadError(f"This CSV file could not be read: {error}") from error


def _clean_column_names(columns) -> list[str]:
    """Trim names, fill blanks and make duplicates unique."""
    result: list[str] = []
    for position, column in enumerate(columns, start=1):
        name = re.sub(r"\s+", " ", str(column)).strip()
        if not name or name.startswith("Unnamed:"):
            name = f"Column {position}"
        candidate, suffix = name, 2
        while candidate in result:
            candidate, suffix = f"{name} ({suffix})", suffix + 1
        result.append(candidate)
    return result


def _convert_types(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    notes: list[str] = []
    for column in df.columns:
        series = df[column]
        if not (pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series)):
            continue
        text = series.dropna().astype(str).str.strip()
        text = text[text != ""]
        if text.empty:
            continue

        numbers = _parse_numbers(text)
        if numbers is not None:
            df[column] = numbers.reindex(df.index)
            notes.append(_note(column, "numbers", text, numbers))
            continue

        dates, date_format = _parse_dates(text)
        if dates is not None:
            df[column] = dates.reindex(df.index)
            notes.append(_note(column, f"dates{date_format}", text, dates))
    return df, notes


def _note(column: str, kind: str, text: pd.Series, parsed: pd.Series) -> str:
    failed = int(parsed.isna().sum())
    note = f"'{column}' was read as {kind}."
    return note + (f" {failed} of {len(text)} values could not be converted and are treated as missing." if failed else "")


def _parse_numbers(text: pd.Series) -> pd.Series | None:
    """Handle values such as "$1,234.50", "(200)" and "12%"."""
    if text.str.match(r"^0\d+$").any():
        return None  # leading zeros mean codes (ZIP, phone), not quantities
    cleaned = text.str.replace(r"^\((.*)\)$", r"-\1", regex=True)  # accounting negatives
    cleaned = cleaned.str.replace(r"[,\s$€£₹%]", "", regex=True)
    numbers = pd.to_numeric(cleaned, errors="coerce")
    return numbers if numbers.notna().mean() >= MIN_PARSE_RATE else None


def _parse_dates(text: pd.Series) -> tuple[pd.Series | None, str]:
    if text.str.contains(DATE_LIKE).mean() < MIN_PARSE_RATE:
        return None, ""

    # 03/04/2025 is ambiguous. Look for a first or second part above 12 to decide the order.
    day_first, label = False, ""
    parts = text.str.extract(r"^(\d{1,2})[-/.](\d{1,2})[-/.]\d{2,4}").dropna().astype(int)
    if not parts.empty:
        day_first = bool((parts[0] > 12).any() and not (parts[1] > 12).any())
        certain = bool((parts > 12).any().any())
        label = f" ({'day' if day_first else 'month'} first{'' if certain else ', assumed: the order is ambiguous'})"

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        dates = pd.to_datetime(text, errors="coerce", dayfirst=day_first, format="mixed", utc=True).dt.tz_localize(None)
    return (dates, label) if dates.notna().mean() >= MIN_PARSE_RATE else (None, "")
