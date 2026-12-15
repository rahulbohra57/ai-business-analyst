"""Visualization Agent: decides whether charts help and builds them with Plotly.

The LLM only suggests a chart type and columns. build_chart() checks every suggestion
and refuses or corrects charts that would mislead.
"""
from typing import Literal

import pandas as pd
import plotly.graph_objects as go
from pandas.api import types
from pydantic import BaseModel, Field

from utils.data_tools import MISSING, ToolInputError, resolve_column
from utils.llm_config import LLMError, ask_json
from workflow.state import AnalystState, log, notify

NAME = "Visualization Agent"
ChartType = Literal["bar", "line", "pie", "scatter", "histogram", "box", "heatmap"]

# Colour-blind safe order. Colours are assigned in this order and never recycled.
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
NEUTRAL = "#a6a6a6"  # for "(missing)", which is not a real category
SEQUENTIAL = [[0, "#cce3fd"], [0.5, "#338ced"], [1, "#0e3d7e"]]
DIVERGING = [[0, "#257de0"], [0.5, "#efefef"], [1, "#ec4647"]]
MAX_BARS, MAX_SERIES, MAX_SLICES, MAX_POINTS = 25, 8, 6, 5000

PROMPT = """You choose charts for a business analysis. Return between 0 and 3 charts.

Sources: 1, 2, 3... are the calculated results. 0 is the raw dataset.
- line: change over time (source 1+). x is the time column, y a number, color an optional category.
- bar: compare categories (source 1+). x is the category, y a number, color an optional second category.
- pie: share of a total, only with 6 or fewer categories (source 1+).
- heatmap: correlations, or a number across two categories (source 1+). x and y are the two categories, color is the number.
- scatter: relationship between two number columns (source 0, or a result with one point per row).
- histogram: distribution of one number column, x only (source 0).
- box: spread of a number y, optionally by category x (source 0).

Use exact column names of the chosen source. Return no charts if a single number answers the question.
Do not plot the same information twice. Titles say what is shown, without conclusions."""


class ChartSpec(BaseModel):
    source: int
    chart_type: ChartType
    x: str | None = None
    y: str | None = None
    color: str | None = None
    title: str = ""


class ChartPlan(BaseModel):
    charts: list[ChartSpec] = Field(default_factory=list)


class ChartError(ValueError):
    """The suggested chart is impossible or would be misleading."""


def visualization_agent(state: AnalystState) -> dict:
    notify("Generating visualizations...")
    results = state["results"]
    if all(len(r["table"]) < 2 for r in results):
        return {"charts": [], "trace": [log(NAME, "No chart needed: the answer is a single value.")]}

    details: list[str] = []
    try:
        plan = ask_json(state["llm"], ChartPlan, PROMPT, _describe_sources(state))
        specs = plan.charts[:3]
        if not specs:
            return {"charts": [], "trace": [log(NAME, "No chart needed for this question.")]}
    except LLMError as error:
        details.append(f"Chart suggestions were unavailable ({error}). A standard chart was used instead.")
        specs = []

    charts = []
    for spec in specs:
        try:
            charts.append(build_chart(spec, results, state["df"], state["profile"]))
        except (ChartError, ToolInputError) as error:
            details.append(f"Skipped a {spec.chart_type} chart: {error}")
    if not charts:
        charts = _standard_chart(state, details)

    details = [f"{c['type']}: {c['title']}" for c in charts] + details
    status = "ok" if charts else "warning"
    return {"charts": charts, "trace": [log(NAME, f"Created {len(charts)} chart(s).", details, status)]}


def _describe_sources(state: AnalystState) -> str:
    lines = [f"Question: {state['question']}", "", f"Source 0: raw dataset, number columns: {', '.join(state['profile']['numeric'])}; "
             f"category columns: {', '.join(state['profile']['categorical'])}"]
    for number, result in enumerate(state["results"], 1):
        table = result["table"]
        lines.append(f"\nSource {number}: {result['title']} ({result['tool']}, {len(table)} rows)\n{table.head(4).to_csv(index=False)}")
    return "\n".join(lines)


def _standard_chart(state: AnalystState, details: list[str]) -> list[dict]:
    """Rule-based fallback: the first result that fits a line, bar or heatmap."""
    for number, result in enumerate(state["results"], 1):
        table = result["table"]
        if result["tool"] not in ("aggregate", "ratio", "growth", "compare_trends", "correlations") or len(table) < 2:
            continue
        labels = [c for c in table.columns if not types.is_numeric_dtype(table[c])]
        numbers = [c for c in table.columns if types.is_numeric_dtype(table[c]) and not types.is_bool_dtype(table[c])]
        if not labels or not numbers:
            continue
        if result["tool"] == "correlations":
            spec = ChartSpec(source=number, chart_type="heatmap")
        else:
            y = "Change %" if "Change %" in numbers else numbers[0]
            color = labels[1] if len(labels) > 1 and labels[1] not in ("Trend", "Unusual") else None
            spec = ChartSpec(source=number, chart_type="line" if _is_time(labels[0]) else "bar", x=labels[0], y=y, color=color)
        try:
            return [build_chart(spec, state["results"], state["df"], state["profile"])]
        except (ChartError, ToolInputError) as error:
            details.append(f"Standard chart not possible: {error}")
    return []


# ---------- chart construction ----------

def build_chart(spec: ChartSpec, results: list[dict], df: pd.DataFrame, profile: dict) -> dict:
    if not 0 <= spec.source <= len(results):
        raise ChartError(f"source {spec.source} does not exist.")
    raw = spec.source == 0
    result = None if raw else results[spec.source - 1]
    table = df if raw else result["table"]
    kind = spec.chart_type

    if raw and kind in ("bar", "line", "pie", "heatmap"):
        raise ChartError("this chart type needs calculated results, not raw records.")
    if not raw and kind in ("histogram", "box"):
        raise ChartError("distributions must be drawn from the raw records, not from aggregated results.")

    if kind == "heatmap":
        figure, title = _heatmap(spec, result)
    else:
        x = resolve_column(table, spec.x) if spec.x else None
        y = resolve_column(table, spec.y) if spec.y else None
        color = resolve_column(table, spec.color) if spec.color else None
        if color in (x, y):
            color = None
        if kind == "pie" and (problem := _pie_problem(table, x, y, result)):
            kind = "bar"  # same data, safer form
            if problem == "negative" and color:
                color = None
        builder = {"bar": _bar, "line": _line, "pie": _pie, "scatter": _scatter, "histogram": _histogram, "box": _box}[kind]
        figure, title = builder(table, x, y, color)
        if raw:
            title = f"{spec.title or title} (all records)"
            spec = spec.model_copy(update={"title": title})

    title = (spec.title or title).strip()[:110]
    return {"title": title, "type": kind, "figure": _style(figure, title)}


def _number(table: pd.DataFrame, column: str | None, axis: str) -> None:
    if not column or not types.is_numeric_dtype(table[column]) or types.is_bool_dtype(table[column]):
        raise ChartError(f"the {axis} axis needs a number column.")


def _is_time(column: str) -> bool:
    return column.endswith(("(day)", "(week)", "(month)", "(quarter)", "(year)"))


def _series(table: pd.DataFrame, color: str | None, y: str) -> list[tuple[str, str, pd.DataFrame]]:
    """Split into (name, colour, rows). Only the largest series are shown when there are too many."""
    if not color:
        return [("", COLORS[0], table)]
    groups = table.assign(**{color: table[color].astype("string").fillna(MISSING)})
    size = groups.groupby(color)[y].apply(lambda v: v.abs().sum()).sort_values(ascending=False)
    names = sorted(n for n in size.index[:MAX_SERIES] if n != MISSING)
    series = [(name, COLORS[i], groups[groups[color] == name]) for i, name in enumerate(names)]
    if MISSING in size.index[:MAX_SERIES]:
        series.append((MISSING, NEUTRAL, groups[groups[color] == MISSING]))
    return series


def _limit_note(table: pd.DataFrame, color: str | None) -> str:
    count = table[color].nunique(dropna=False) if color else 0
    return f" (largest {MAX_SERIES} of {count})" if count > MAX_SERIES else ""


def _bar(table, x, y, color):
    _number(table, y, "y")
    if not x:
        raise ChartError("a bar chart needs a category column.")
    order = list(dict.fromkeys(table[x].astype(str)))
    title = f"{y} by {x}" + _limit_note(table, color)
    if len(order) > MAX_BARS:
        if _is_time(x):
            return _line(table, x, y, color)
        title += f" (first {MAX_BARS} of {len(order)})"
        order = order[:MAX_BARS]
    table = table[table[x].astype(str).isin(order)]
    if table.duplicated([c for c in (x, color) if c]).any():
        raise ChartError("several rows share the same category, so bars would overlap.")

    horizontal = not _is_time(x) and not color and (len(order) > 6 or max(map(len, order)) > 14)
    figure = go.Figure()
    for name, shade, part in _series(table, color, y):
        labels, values = part[x].astype(str), part[y]
        figure.add_bar(x=values if horizontal else labels, y=labels if horizontal else values, name=name,
                       orientation="h" if horizontal else "v", marker=dict(color=shade, cornerradius=4),
                       hovertemplate=f"%{{{'y' if horizontal else 'x'}}}<br>{y}: %{{{'x' if horizontal else 'y'}:,.2f}}<extra>{name}</extra>")
    if horizontal:
        figure.update_yaxes(type="category", categoryorder="array", categoryarray=order[::-1])
        figure.update_xaxes(title=y)
    else:
        figure.update_xaxes(type="category", categoryorder="array", categoryarray=order, title=x)
        figure.update_yaxes(title=y)
    figure.update_layout(barmode="group", bargap=0.35, showlegend=bool(color), meta={"bars": len(order) if horizontal else 0})
    return figure, title


def _line(table, x, y, color):
    _number(table, y, "y")
    if not x or not (_is_time(x) or types.is_numeric_dtype(table[x]) or x.endswith(("(day of week)", "(month of year)"))):
        raise ChartError("a line chart needs a time column on the x axis.")
    if table.duplicated([c for c in (x, color) if c]).any():
        raise ChartError("several rows share the same period. A colour column is needed.")
    ordered = _is_time(x) or types.is_numeric_dtype(table[x])
    order = sorted(table[x].dropna().unique()) if ordered else list(dict.fromkeys(table[x]))
    figure = go.Figure()
    for name, shade, part in _series(table, color, y):
        # Missing periods become gaps instead of being bridged by a line.
        part = part.set_index(x)[y].reindex(order)
        figure.add_scatter(x=order, y=part, name=name, mode="lines+markers" if len(order) <= 36 else "lines",
                           line=dict(color=shade, width=2), marker=dict(size=7), connectgaps=False,
                           hovertemplate=f"%{{x}}<br>{y}: %{{y:,.2f}}<extra>{name}</extra>")
    figure.update_xaxes(type="category" if not types.is_numeric_dtype(table[x]) else None, title=x, nticks=12)
    figure.update_yaxes(title=y, rangemode="tozero")  # a cut-off axis would exaggerate small changes
    figure.update_layout(showlegend=bool(color), hovermode="x unified" if color else "closest")
    return figure, f"{y} over time" + _limit_note(table, color)


def _pie_problem(table, x, y, result) -> str:
    """A pie is honest only for a few positive parts that add up to a complete total."""
    _number(table, y, "y")
    if (table[y].dropna() < 0).any():
        return "negative"
    additive = "(sum)" in y or "(count)" in y
    partial = any(note.startswith("Showing") for note in result["notes"])
    if len(table) > MAX_SLICES or len(table) < 2 or not additive or partial or not x or table[x].duplicated().any() or table[y].sum() <= 0:
        return "unsuitable"
    return ""


def _pie(table, x, y, color):
    names = table[x].astype(str)
    shades = [NEUTRAL if name == MISSING else COLORS[i] for i, name in enumerate(names)]
    figure = go.Figure(go.Pie(labels=names, values=table[y], hole=0.45, sort=False,
                              marker=dict(colors=shades, line=dict(color="white", width=2)), textinfo="label+percent",
                              textposition="outside", hovertemplate="%{label}<br>%{value:,.2f} (%{percent})<extra></extra>"))
    figure.update_layout(showlegend=False)
    return figure, f"Share of {y} by {x}"


def _scatter(table, x, y, color):
    _number(table, x, "x"), _number(table, y, "y")
    points = table[list(dict.fromkeys(c for c in (x, y, color) if c))].dropna(subset=[x, y])
    if points.empty:
        raise ChartError("there are no complete pairs of values.")
    title = f"{y} against {x}"
    if len(points) > MAX_POINTS:
        points = points.sample(MAX_POINTS, random_state=0)
        title += f" (random sample of {MAX_POINTS:,})"
    if color and points[color].nunique() > 3:
        color = None  # more than three colours cannot be told apart in a cloud of points
    figure = go.Figure()
    for name, shade, part in _series(points, color, y):
        figure.add_scatter(x=part[x], y=part[y], mode="markers", name=name, opacity=0.65,
                           marker=dict(color=shade, size=8, line=dict(color="white", width=1)),
                           hovertemplate=f"{x}: %{{x:,.2f}}<br>{y}: %{{y:,.2f}}<extra>{name}</extra>")
    figure.update_xaxes(title=x)
    figure.update_yaxes(title=y)
    figure.update_layout(showlegend=bool(color))
    return figure, title


def _histogram(table, x, y, color):
    x = x or y
    _number(table, x, "x")
    figure = go.Figure(go.Histogram(x=table[x].dropna(), nbinsx=40, marker=dict(color=COLORS[0], line=dict(color="white", width=1)),
                                    hovertemplate=f"{x}: %{{x}}<br>Records: %{{y:,}}<extra></extra>"))
    figure.update_xaxes(title=x)
    figure.update_yaxes(title="Number of records")
    figure.update_layout(bargap=0.03, showlegend=False)
    return figure, f"Distribution of {x}"


def _box(table, x, y, color):
    if not y:
        x, y = None, x
    _number(table, y, "y")
    title = f"Spread of {y}" + (f" by {x}" if x else "")
    figure = go.Figure()
    if x:
        groups = table[x].astype("string").fillna(MISSING)
        names = groups.value_counts().index
        if len(names) > 12:
            title += f" (12 largest of {len(names)})"
        for name in names[:12]:
            figure.add_box(y=table.loc[groups == name, y].dropna(), name=str(name), marker_color=COLORS[0], boxpoints="outliers")
        figure.update_xaxes(title=x)
    else:
        figure.add_box(y=table[y].dropna(), name=y, marker_color=COLORS[0], boxpoints="outliers")
    figure.update_yaxes(title=y)
    figure.update_layout(showlegend=False)
    return figure, title


def _heatmap(spec: ChartSpec, result: dict):
    table = result["table"]
    if result["tool"] == "correlations":
        pairs = [(a, b, r) for a, b, r in zip(table["Column A"], table["Column B"], table["Correlation"])]
        names = sorted(set(table["Column A"]) | set(table["Column B"]))
        grid = pd.DataFrame(float("nan"), index=names, columns=names)
        for a, b, r in pairs:
            grid.loc[a, b] = grid.loc[b, a] = r
        for name in names:
            grid.loc[name, name] = 1.0
        scale = dict(colorscale=DIVERGING, zmin=-1, zmax=1)
        x_title = y_title = None
        title, digits = "Correlation between number columns", ".2f"
    else:
        if not (spec.x and spec.y and spec.color):
            raise ChartError("a heatmap needs two category columns and a number column.")
        x, y, value = (resolve_column(table, c) for c in (spec.x, spec.y, spec.color))
        _number(table, value, "colour")
        if len({x, y, value}) < 3 or table.duplicated([x, y]).any():
            raise ChartError("each combination of the two categories must appear exactly once.")
        grid = table.pivot(index=y, columns=x, values=value)
        if grid.size > 1500:
            raise ChartError("there are too many combinations to read.")
        limit = float(grid.abs().max().max())
        scale = dict(colorscale=DIVERGING, zmin=-limit, zmax=limit) if (grid < 0).any().any() else dict(colorscale=SEQUENTIAL)
        x_title, y_title, title, digits = x, y, f"{value} by {y} and {x}", ",.0f"
    figure = go.Figure(go.Heatmap(z=grid.to_numpy(dtype=float), x=[str(c) for c in grid.columns], y=[str(i) for i in grid.index], xgap=2, ygap=2,
                                  texttemplate=f"%{{z:{digits}}}" if grid.size <= 100 else None, hoverongaps=False,
                                  hovertemplate="%{y} / %{x}: %{z:,.2f}<extra></extra>", **scale))
    figure.update_xaxes(type="category", title=x_title)
    figure.update_yaxes(type="category", title=y_title, autorange="reversed")
    return figure, title


def _style(figure: go.Figure, title: str) -> go.Figure:
    bars = (figure.layout.meta or {}).get("bars", 0)
    figure.update_layout(title=dict(text=title, font=dict(size=16)), template="plotly_white", paper_bgcolor="white", plot_bgcolor="white",
                         font=dict(family="Arial, sans-serif", color="#444444", size=12), height=max(420, 130 + bars * 28),
                         margin=dict(l=20, r=20, t=60, b=20), legend=dict(title=None))
    figure.update_xaxes(automargin=True, gridcolor="#eeeeee", zerolinecolor="#cccccc")
    figure.update_yaxes(automargin=True, gridcolor="#eeeeee", zerolinecolor="#cccccc")
    return figure
