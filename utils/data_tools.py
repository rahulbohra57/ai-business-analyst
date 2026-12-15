"""The only calculations the AI is allowed to run.

The LLM never writes code. It picks one of the functions below and fills in the
arguments. Every column name, aggregation and filter is validated here before
Pandas touches the data, so there is no eval(), exec() or df.query() anywhere.

Each function returns {"table": DataFrame, "notes": [str]}.
"""
import difflib
import re
from typing import Literal

import numpy as np
import pandas as pd
from langchain_core.tools import StructuredTool
from pandas.api import types
from pydantic import BaseModel, Field

MAX_ROWS = 1000
MISSING = "(missing)"
Grain = Literal["day", "week", "month", "quarter", "year", "day_of_week", "month_of_year"]
PERIOD_CODES = {"day": "D", "week": "W", "month": "M", "quarter": "Q", "year": "Y"}
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September",
          "October", "November", "December"]


class ToolInputError(ValueError):
    """The requested operation is not valid for this dataset."""


class Filter(BaseModel):
    column: str
    operator: Literal["equals", "not_equals", "greater_than", "at_least", "less_than", "at_most",
                      "contains", "is_missing", "is_not_missing"]
    values: list[str | float] = Field(default_factory=list, description="Several values mean any of them (equals/contains) or none of them (not_equals). Dates as YYYY-MM-DD.")


class Metric(BaseModel):
    column: str
    aggregation: Literal["sum", "mean", "median", "min", "max", "std", "count", "count_distinct"]
    operation: Literal["multiply", "divide", "add", "subtract"] | None = Field(None, description="Optional row-level calculation with second_column, e.g. quantity multiply price.")
    second_column: str | None = None


# ---------- validation helpers ----------

def resolve_column(df: pd.DataFrame, name: str) -> str:
    """Return the real column name, tolerating only case, space and underscore differences."""
    if name in df.columns:
        return name
    simplify = lambda text: re.sub(r"[\s_\-]+", "", str(text)).lower()
    matches = [c for c in df.columns if simplify(c) == simplify(name)]
    if len(matches) == 1:
        return matches[0]
    close = difflib.get_close_matches(str(name), list(df.columns), n=3)
    hint = f" Did you mean {', '.join(close)}?" if close else ""
    raise ToolInputError(f"Column '{name}' does not exist.{hint} Available columns: {', '.join(df.columns)}")


def _apply_filters(df: pd.DataFrame, filters: list[Filter] | None, notes: list[str]) -> pd.DataFrame:
    for item in filters or []:
        column = resolve_column(df, item.column)
        series = df[column]
        if item.operator == "is_missing":
            mask = series.isna()
        elif item.operator == "is_not_missing":
            mask = series.notna()
        else:
            if not item.values:
                raise ToolInputError(f"The filter on '{column}' needs at least one value.")
            mask = _filter_mask(series, column, item)
        df = df[mask]
        shown = ", ".join(map(str, item.values))
        notes.append(f"Filter: {column} {item.operator.replace('_', ' ')} {shown}".strip() + f" ({len(df):,} rows left)")
    if df.empty:
        raise ToolInputError("No rows match these filters. Check the filter values against the dataset.")
    return df


def _filter_mask(series: pd.Series, column: str, item: Filter) -> pd.Series:
    if item.operator == "contains":
        text = series.astype("string").str.lower()
        mask = pd.Series(False, index=series.index)
        for value in item.values:
            mask |= text.str.contains(str(value).lower(), regex=False).fillna(False).astype(bool)
        return mask

    is_date = types.is_datetime64_any_dtype(series)
    is_number = types.is_numeric_dtype(series) and not types.is_bool_dtype(series)
    try:
        if is_date:
            values = [pd.Timestamp(str(v)) for v in item.values]
        elif is_number:
            values = [float(v) for v in item.values]
        else:
            values = [str(v).strip().lower() for v in item.values]
            series = series.astype("string").str.strip().str.lower()
    except (ValueError, TypeError) as error:
        raise ToolInputError(f"The value {item.values} does not fit column '{column}'.") from error

    if is_date:  # compare whole days, so "at most 2025-12-31" includes that afternoon
        series = series.dt.normalize()
    if item.operator == "equals":
        return series.isin(values)
    if item.operator == "not_equals":
        return ~series.isin(values)
    if not (is_date or is_number):
        raise ToolInputError(f"'{item.operator}' only works on number or date columns, and '{column}' is text.")
    compare = {"greater_than": series.gt, "at_least": series.ge, "less_than": series.lt, "at_most": series.le}
    return compare[item.operator](values[0])


def _metric_values(df: pd.DataFrame, metric: Metric, identifiers: list[str], notes: list[str]) -> tuple[pd.Series, str]:
    """Return the row-level values to aggregate and a readable label."""
    column = resolve_column(df, metric.column)
    values, name = df[column], column
    if metric.operation or metric.second_column:
        if not (metric.operation and metric.second_column):
            raise ToolInputError("A row-level calculation needs both 'operation' and 'second_column'.")
        second = resolve_column(df, metric.second_column)
        for c in (column, second):
            _require_number(df, c, identifiers)
        other = df[second]
        if metric.operation == "divide":
            zeros = int((other == 0).sum())
            if zeros:
                notes.append(f"{zeros:,} rows with {second} = 0 were left out to avoid dividing by zero.")
            values = values / other.where(other != 0)
        else:
            values = {"multiply": values * other, "add": values + other, "subtract": values - other}[metric.operation]
        name = f"{column} {dict(multiply='×', divide='÷', add='+', subtract='−')[metric.operation]} {second}"

    is_date = types.is_datetime64_any_dtype(values)
    if metric.aggregation not in ("count", "count_distinct") and not (is_date and metric.aggregation in ("min", "max")):
        _require_number(df, column, identifiers)
        values = values.astype(float)
    missing = int(values.isna().sum())
    if missing:
        note = f"{missing:,} rows with no {name} value were ignored."
        if note not in notes:
            notes.append(note)
    return values, f"{name} ({metric.aggregation.replace('_', ' ')})"


def _require_number(df: pd.DataFrame, column: str, identifiers: list[str]) -> None:
    if column in identifiers:
        raise ToolInputError(f"'{column}' is an identifier. Only count or count_distinct make sense for it.")
    if not types.is_numeric_dtype(df[column]):
        raise ToolInputError(f"'{column}' is not a number column, so it cannot be used in this calculation.")


def _period_labels(df: pd.DataFrame, date_column: str, grain: Grain) -> tuple[pd.Series, str]:
    column = resolve_column(df, date_column)
    if not types.is_datetime64_any_dtype(df[column]):
        raise ToolInputError(f"'{column}' is not a date column.")
    dates, label = df[column], f"{column} ({grain.replace('_', ' ')})"
    if grain == "day_of_week":
        return pd.Categorical(dates.dt.day_name(), categories=WEEKDAYS, ordered=True), label
    if grain == "month_of_year":
        return pd.Categorical(dates.dt.month_name(), categories=MONTHS, ordered=True), label
    return dates.dt.to_period(PERIOD_CODES[grain]), label


def _period_text(values: pd.Series) -> pd.Series:
    """Readable and sortable: 2025, 2025-Q1, 2025-01, 2025-01-31 (weeks use their first day)."""
    if isinstance(values.dtype, pd.PeriodDtype):
        code = values.dtype.freq.freqstr
        if code.startswith("W"):
            return values.dt.start_time.dt.strftime("%Y-%m-%d")
        if code.startswith("Q"):
            return values.map(lambda p: f"{p.year}-Q{p.quarter}" if pd.notna(p) else None)
    return values.astype("string")


def _build_keys(df, group_by, date_column, time_grain, notes) -> tuple[pd.DataFrame, list[str], str | None]:
    """Columns to group by. Missing categories stay visible as "(missing)"."""
    keys, names, period = pd.DataFrame(index=df.index), [], None
    if bool(date_column) != bool(time_grain):
        raise ToolInputError("Grouping by time needs both 'date_column' and 'time_grain'.")
    if date_column:
        values, period = _period_labels(df, date_column, time_grain)
        keys[period] = values
        names.append(period)
        missing = int(keys[period].isna().sum())
        if missing:
            notes.append(f"{missing:,} rows without a date were left out.")
    for column in dict.fromkeys(resolve_column(df, c) for c in group_by or []):
        keys[column] = df[column].astype("string").fillna(MISSING) if not types.is_numeric_dtype(df[column]) else df[column]
        names.append(column)
    return keys, names, period


def _aggregate_series(values: pd.Series, keys: pd.DataFrame, names: list[str], aggregation: str):
    if aggregation == "count_distinct":
        aggregation = "nunique"
    options = {"min_count": 1} if aggregation == "sum" else {}  # an all-missing group is unknown, not zero
    if not names:
        return values.sum(min_count=1) if aggregation == "sum" else getattr(values, aggregation)()
    grouped = values.groupby([keys[n] for n in names], observed=True, dropna=True)
    return getattr(grouped, aggregation)(**options)


def _tidy(table: pd.DataFrame) -> pd.DataFrame:
    """Plain types and rounding, ready for display, charts and prompts."""
    table = table.reset_index(drop=True)
    for column in table.columns:
        if isinstance(table[column].dtype, (pd.PeriodDtype, pd.CategoricalDtype)):
            table[column] = _period_text(table[column])
        elif types.is_datetime64_any_dtype(table[column]):
            table[column] = table[column].dt.strftime("%Y-%m-%d")
        elif types.is_float_dtype(table[column]):
            table[column] = table[column].replace([np.inf, -np.inf], np.nan).round(4)
    return table


def _partial_period_note(dates: pd.Series, grain: str, notes: list[str]) -> None:
    """Warn when the last period is cut off, because it would look like a fall."""
    if grain in ("week", "month", "quarter", "year"):
        last = dates.max()
        days_left = (last.to_period(PERIOD_CODES[grain]).end_time.normalize() - last.normalize()).days
        if days_left > {"week": 2, "month": 5, "quarter": 14, "year": 45}[grain]:
            notes.append(f"The data ends on {last:%Y-%m-%d}, so the last {grain} is probably incomplete.")


# ---------- the approved operations ----------

def make_tools(df: pd.DataFrame, profile: dict) -> list[StructuredTool]:
    """Build the tools for one dataset. The DataFrame is never modified."""
    identifiers = profile["identifiers"]

    def aggregate(metrics: list[Metric], group_by: list[str] | None = None, date_column: str | None = None,
                  time_grain: Grain | None = None, filters: list[Filter] | None = None,
                  sort: Literal["highest_first", "lowest_first"] | None = None, limit: int | None = None) -> dict:
        """Totals, averages, counts, rankings and breakdowns, optionally per category and/or time period. Use sort and limit for top/bottom N (sorted by the first metric)."""
        notes: list[str] = []
        if not metrics:
            raise ToolInputError("At least one metric is required.")
        data = _apply_filters(df, filters, notes)
        keys, names, period = _build_keys(data, group_by, date_column, time_grain, notes)
        columns = {}
        for metric in metrics[:5]:
            values, label = _metric_values(data, metric, identifiers, notes)
            columns[label] = _aggregate_series(values, keys, names, metric.aggregation)
        if not names:
            return {"table": _tidy(pd.DataFrame([columns])), "notes": notes}

        table = pd.DataFrame(columns).reset_index()
        first = list(columns)[0]
        # Shares use the full total, before any limit is applied.
        if metrics[0].aggregation in ("sum", "count") and len(names) == 1:
            total = table[first].sum()
            if total > 0 and (table[first].dropna() >= 0).all():
                table[f"{first} % of total"] = table[first] / total * 100
        if period:
            _partial_period_note(data[resolve_column(data, date_column)], time_grain, notes)
        if sort or not period:
            table = table.sort_values(first, ascending=sort == "lowest_first", kind="stable", na_position="last")
        groups, size = len(table), max(1, min(limit or MAX_ROWS, MAX_ROWS))
        if groups > size:
            notes.append(f"Showing {size:,} of {groups:,} groups.")
        return {"table": _tidy(table.head(size)), "notes": notes}

    def ratio(numerator: Metric, denominator: Metric, label: str, group_by: list[str] | None = None,
              date_column: str | None = None, time_grain: Grain | None = None, filters: list[Filter] | None = None) -> dict:
        """One aggregate divided by another, e.g. average order value = sum of revenue / count_distinct of order ID. Use for per-order, per-customer and rate metrics."""
        notes: list[str] = []
        data = _apply_filters(df, filters, notes)
        keys, names, period = _build_keys(data, group_by, date_column, time_grain, notes)
        top_values, top_label = _metric_values(data, numerator, identifiers, notes)
        bottom_values, bottom_label = _metric_values(data, denominator, identifiers, notes)
        top = _aggregate_series(top_values, keys, names, numerator.aggregation)
        bottom = _aggregate_series(bottom_values, keys, names, denominator.aggregation)
        if top_label == bottom_label:
            raise ToolInputError("The numerator and denominator are the same.")
        label = label.strip()[:60] or "Ratio"
        if label in [*names, top_label, bottom_label]:
            label += " (ratio)"
        notes.append(f"{label} = {top_label} ÷ {bottom_label}")
        if not names:
            if not bottom or pd.isna(bottom):
                raise ToolInputError("The denominator is zero, so this ratio is undefined.")
            return {"table": _tidy(pd.DataFrame([{label: top / bottom, top_label: top, bottom_label: bottom}])), "notes": notes}
        table = pd.DataFrame({label: top / bottom.where(bottom != 0), top_label: top, bottom_label: bottom}).reset_index()
        if not period:
            table = table.sort_values(label, ascending=False, na_position="last")
        return {"table": _tidy(table.head(MAX_ROWS)), "notes": notes}

    def growth(metric: Metric, date_column: str, time_grain: Literal["day", "week", "month", "quarter", "year"],
               filters: list[Filter] | None = None) -> dict:
        """Period-over-period change and % growth of one metric (e.g. month-over-month revenue), flagging unusual periods."""
        notes: list[str] = []
        data = _apply_filters(df, filters, notes)
        keys, names, period = _build_keys(data, None, date_column, time_grain, notes)
        values, label = _metric_values(data, metric, identifiers, notes)
        series = _aggregate_series(values, keys, names, metric.aggregation)
        if len(series) < 2:
            raise ToolInputError(f"Growth needs at least two periods, but the data covers only one {time_grain}.")
        # Put skipped periods back so "previous period" really is the previous one.
        full_range = pd.period_range(series.index.min(), series.index.max(), freq=series.index.freq)
        if len(full_range) > len(series):
            notes.append(f"{len(full_range) - len(series)} {time_grain}(s) in the range have no records.")
            series = series.reindex(full_range, fill_value=0 if metric.aggregation in ("sum", "count", "count_distinct") else np.nan)
        previous = series.shift(1)
        change = (series - previous).astype(float)
        percent = change / previous.where(previous > 0) * 100  # undefined from a zero or negative base
        spread = percent.std()
        unusual = (percent - percent.mean()).abs() > 2 * spread if len(percent) >= 8 and spread > 0 else pd.Series(False, index=series.index)
        _partial_period_note(data[resolve_column(data, date_column)], time_grain, notes)
        if unusual.any():
            notes.append("'Unusual' marks growth more than 2 standard deviations from the average growth.")
        table = pd.DataFrame({period: series.index, label: series.to_numpy(), "Change": change.to_numpy(),
                              "Growth %": percent.to_numpy(), "Unusual": unusual.to_numpy()})
        return {"table": _tidy(table.tail(MAX_ROWS)), "notes": notes}

    def compare_trends(metric: Metric, group_by: str, date_column: str,
                       time_grain: Literal["week", "month", "quarter", "year"] = "month", filters: list[Filter] | None = None) -> dict:
        """Find which categories are declining or growing over time (e.g. products with falling sales). Compares the earlier half of the periods with the later half."""
        notes: list[str] = []
        data = _apply_filters(df, filters, notes)
        keys, names, _ = _build_keys(data, [group_by], date_column, time_grain, notes)
        values, label = _metric_values(data, metric, identifiers, notes)
        wide = _aggregate_series(values, keys, names, metric.aggregation).unstack()
        if len(wide) < 4:
            raise ToolInputError(f"Trend comparison needs at least 4 periods, but there are {len(wide)}. Try a smaller time_grain.")
        additive = metric.aggregation in ("sum", "count", "count_distinct")
        wide = wide.reindex(pd.period_range(wide.index.min(), wide.index.max(), freq=wide.index.freq))
        wide = (wide.fillna(0) if additive else wide).astype(float)
        half = len(wide) // 2  # with an odd number of periods the middle one is skipped
        early, late = wide.iloc[:half].mean(), wide.iloc[-half:].mean()
        percent = (late - early) / early.where(early > 0) * 100
        steps = np.arange(len(wide))
        slope = wide.apply(lambda s: np.polyfit(steps[s.notna()], s.dropna(), 1)[0] if s.notna().sum() >= 3 else np.nan)
        trend = np.select([(percent < -5) & (slope < 0), (percent > 5) & (slope > 0)], ["Declining", "Growing"], "No clear trend")
        name = names[-1]
        text = _period_text(pd.Series(wide.index))
        notes.append(f"Compares the {time_grain}ly average of {text.iloc[0]} to {text.iloc[half - 1]} with {text.iloc[-half]} to {text.iloc[-1]}. "
                     "'Declining' and 'Growing' need a change above 5% and a fitted trend in the same direction.")
        if len(wide) < 24 and time_grain != "year":
            notes.append("With less than two years of data, seasonality may explain part of these changes.")
        _partial_period_note(data[resolve_column(data, date_column)], time_grain, notes)
        table = pd.DataFrame({name: wide.columns, f"Earlier average {label}": early.to_numpy(), f"Later average {label}": late.to_numpy(),
                              "Change %": percent.to_numpy(), "Trend": trend}).sort_values("Change %")
        return {"table": _tidy(table.head(MAX_ROWS)), "notes": notes}

    def correlations(columns: list[str] | None = None, filters: list[Filter] | None = None) -> dict:
        """Pearson correlation between every pair of number columns (or only the given ones)."""
        notes: list[str] = []
        data = _apply_filters(df, filters, notes)
        chosen = list(dict.fromkeys(resolve_column(df, c) for c in columns or profile["numeric"]))[:20]
        for column in chosen:
            _require_number(df, column, identifiers)
        if len(chosen) < 2:
            raise ToolInputError("Correlation needs at least two number columns.")
        rows = []
        for i, first in enumerate(chosen):
            for second in chosen[i + 1:]:
                pair = data[[first, second]].dropna().astype(float)
                if len(pair) < 3 or pair[first].nunique() < 2 or pair[second].nunique() < 2:
                    notes.append(f"{first} and {second}: not enough variation to measure.")
                    continue
                r = pair[first].corr(pair[second])
                strength = "Strong" if abs(r) >= .7 else "Moderate" if abs(r) >= .4 else "Weak" if abs(r) >= .2 else "Negligible"
                rows.append({"Column A": first, "Column B": second, "Correlation": r, "Strength": strength, "Rows": len(pair)})
        if not rows:
            raise ToolInputError("No pair of columns had enough data to measure a correlation.")
        notes.append("Correlation shows that two columns move together. It does not show that one causes the other.")
        return {"table": _tidy(pd.DataFrame(rows).sort_values("Correlation", key=abs, ascending=False)), "notes": notes}

    def outliers(column: str, filters: list[Filter] | None = None, limit: int = 10) -> dict:
        """The most unusual individual records for one number column, using the interquartile range (IQR) rule."""
        notes: list[str] = []
        data = _apply_filters(df, filters, notes)
        name = resolve_column(df, column)
        _require_number(df, name, identifiers)
        values = data[name].dropna().astype(float)
        if len(values) < 10:
            raise ToolInputError("Outlier detection needs at least 10 values.")
        q1, q3 = values.quantile([.25, .75])
        if q1 == q3:
            raise ToolInputError(f"Most values of '{name}' are identical, so the IQR rule cannot separate outliers.")
        low, high = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
        if values.min() >= 0:
            low = max(low, 0.0)  # a negative limit means nothing for values that cannot be negative
        outside = values[(values < low) | (values > high)]
        notes.append(f"{len(outside):,} of {len(values):,} values ({len(outside) / len(values) * 100:.1f}%) fall outside the usual range "
                     f"{low:,.2f} to {high:,.2f}. The median is {values.median():,.2f}.")
        distance = (low - outside).clip(lower=0) + (outside - high).clip(lower=0)
        picked = distance.sort_values(ascending=False).head(max(1, min(limit, 50))).index
        others = [c for c in df.columns if c != name][:7]
        return {"table": _tidy(data.loc[picked, [name, *others]]), "notes": notes}

    def summary_statistics(columns: list[str], group_by: str | None = None, filters: list[Filter] | None = None) -> dict:
        """Count, mean, median, spread and quartiles of number columns. With group_by, compares the distribution of the first column across categories."""
        notes: list[str] = []
        data = _apply_filters(df, filters, notes)
        names = list(dict.fromkeys(resolve_column(df, c) for c in columns))[:15]
        if not names:
            raise ToolInputError("At least one column is required.")
        for name in names:
            _require_number(df, name, identifiers)
        if group_by:
            group = resolve_column(df, group_by)
            stats = data[names[0]].astype(float).groupby(data[group].astype("string").fillna(MISSING)).describe()
            stats = stats.rename_axis(group).reset_index()
            notes.append(f"Statistics of {names[0]}.")
        else:
            stats = data[names].astype(float).describe().T.rename_axis("Column").reset_index()
        return {"table": _tidy(stats.rename(columns={"50%": "median", "25%": "25th percentile", "75%": "75th percentile"}).head(MAX_ROWS)), "notes": notes}

    def data_quality() -> dict:
        """Missing values per column and the number of duplicate rows."""
        table = pd.DataFrame({"Column": df.columns, "Missing values": df.isna().sum().to_numpy(),
                              "Missing %": df.isna().mean().to_numpy() * 100, "Unique values": df.nunique().to_numpy()})
        return {"table": _tidy(table.sort_values("Missing values", ascending=False)),
                "notes": [f"{profile['duplicates']:,} exact duplicate rows among {len(df):,} rows."]}

    def list_records(columns: list[str] | None = None, filters: list[Filter] | None = None, sort_by: str | None = None,
                     sort: Literal["highest_first", "lowest_first"] = "highest_first", limit: int = 10) -> dict:
        """Show individual rows (maximum 50), e.g. the largest orders. Not for totals or rankings of groups."""
        notes: list[str] = []
        data = _apply_filters(df, filters, notes)
        if sort_by:
            data = data.sort_values(resolve_column(df, sort_by), ascending=sort == "lowest_first", na_position="last")
        shown = list(dict.fromkeys(resolve_column(df, c) for c in columns or list(df.columns)[:12]))
        size = max(1, min(limit, 50))
        if len(data) > size:
            notes.append(f"Showing {size} of {len(data):,} matching rows.")
        return {"table": _tidy(data[shown].head(size)), "notes": notes}

    functions = [aggregate, ratio, growth, compare_trends, correlations, outliers, summary_statistics, data_quality, list_records]
    return [StructuredTool.from_function(function) for function in functions]
