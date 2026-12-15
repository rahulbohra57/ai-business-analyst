"""Every tool result is compared with an independent plain-Pandas calculation."""
import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from utils.data_profiler import profile_dataset
from utils.data_tools import ToolInputError, make_tools


@pytest.fixture
def run(sales):
    return runner(sales)


def runner(df):
    tools = {t.name: t for t in make_tools(df, profile_dataset(df))}
    return lambda name, **args: tools[name].invoke(args)


REVENUE = {"column": "Revenue", "aggregation": "sum"}


def test_top_products(run, sales):
    table = run("aggregate", metrics=[REVENUE], group_by=["product"], sort="highest_first", limit=10)["table"]
    expected = sales.groupby("Product")["Revenue"].sum().nlargest(10)
    assert table["Product"].tolist() == expected.index.tolist()
    np.testing.assert_allclose(table["Revenue (sum)"], expected.values)
    np.testing.assert_allclose(table["Revenue (sum) % of total"], expected.values / sales["Revenue"].sum() * 100, atol=1e-4)


def test_best_month(run, sales):
    table = run("aggregate", metrics=[REVENUE], date_column="Order Date", time_grain="month", sort="highest_first", limit=1)["table"]
    expected = sales.groupby(sales["Order Date"].dt.strftime("%Y-%m"))["Revenue"].sum()
    assert table.iloc[0, 0] == expected.idxmax()
    assert table["Revenue (sum)"][0] == pytest.approx(expected.max())


def test_average_order_value_counts_orders_not_lines(run, sales):
    table = run("ratio", numerator=REVENUE, denominator={"column": "Order ID", "aggregation": "count_distinct"}, label="AOV")["table"]
    expected = sales["Revenue"].sum() / sales["Order ID"].nunique()
    assert table["AOV"][0] == pytest.approx(expected, abs=1e-3)
    assert expected != pytest.approx(sales["Revenue"].mean(), rel=0.01)


def test_growth(run, sales):
    table = run("growth", metric=REVENUE, date_column="Order Date", time_grain="month")["table"]
    monthly = sales.groupby(sales["Order Date"].dt.to_period("M"))["Revenue"].sum()
    np.testing.assert_allclose(table["Growth %"][1:], monthly.pct_change().values[1:] * 100, atol=1e-3)
    assert pd.isna(table["Growth %"][0]) and len(table) == 24


def test_declining_products(run):
    result = run("compare_trends", metric=REVENUE, group_by="Product", date_column="Order Date")
    trend = result["table"].set_index("Product")["Trend"]
    assert trend["Wired Headphones"] == "Declining" and trend["Smart Watch"] == "Growing"


def test_correlations(run, sales):
    table = run("correlations")["table"].set_index(["Column A", "Column B"])["Correlation"]
    assert table["Quantity", "Revenue"] == pytest.approx(sales["Quantity"].corr(sales["Revenue"]), abs=1e-3)
    assert len(table) == 3


def test_outliers_find_bulk_orders(run):
    assert run("outliers", column="Quantity", limit=5)["table"]["Quantity"].tolist() == [120, 90, 80, 75, 60]


def test_filters_and_missing_groups(run, sales):
    filters = [{"column": "Category", "operator": "equals", "values": ["electronics"]},
               {"column": "Order Date", "operator": "at_least", "values": ["2025-01-01"]}]
    table = run("aggregate", metrics=[REVENUE], filters=filters)["table"]
    mask = (sales["Category"] == "Electronics") & (sales["Order Date"] >= "2025-01-01")
    assert table["Revenue (sum)"][0] == pytest.approx(sales.loc[mask, "Revenue"].sum())
    by_region = run("aggregate", metrics=[REVENUE], group_by=["Region"])["table"]
    assert "(missing)" in by_region["Region"].tolist()
    assert by_region["Revenue (sum)"].sum() == pytest.approx(sales["Revenue"].sum())


def test_row_level_calculation(run, sales):
    metric = {"column": "Quantity", "aggregation": "sum", "operation": "multiply", "second_column": "Unit Price"}
    table = run("aggregate", metrics=[metric])["table"]
    assert table.iloc[0, 0] == pytest.approx((sales["Quantity"] * sales["Unit Price"]).sum(), abs=1e-3)


@pytest.mark.parametrize("grain,first", [("day_of_week", "Monday"), ("month_of_year", "January"), ("quarter", "2024-Q1"), ("year", "2024"), ("week", "2024-01-01")])
def test_time_labels_are_ordered(run, grain, first):
    assert run("aggregate", metrics=[REVENUE], date_column="Order Date", time_grain=grain)["table"].iloc[0, 0] == first


def test_time_and_category_together(run):
    table = run("aggregate", metrics=[REVENUE], group_by=["Region"], date_column="Order Date", time_grain="quarter")["table"]
    assert table.columns[:2].tolist() == ["Order Date (quarter)", "Region"]


@pytest.mark.parametrize("args", [
    {"metrics": [{"column": "Profit", "aggregation": "sum"}]},
    {"metrics": [{"column": "Order ID", "aggregation": "mean"}]},
    {"metrics": [{"column": "Product", "aggregation": "sum"}]},
    {"metrics": [REVENUE], "filters": [{"column": "Region", "operator": "equals", "values": ["Mars"]}]},
    {"metrics": [REVENUE], "filters": [{"column": "Revenue", "operator": "at_least", "values": ["__import__('os')"]}]},
    {"metrics": [REVENUE], "time_grain": "month"},
])
def test_invalid_requests_are_rejected(run, args):
    with pytest.raises(ToolInputError):
        run("aggregate", **args)


def test_unknown_aggregation_is_rejected(run):
    with pytest.raises(ValidationError):
        run("aggregate", metrics=[{"column": "Revenue", "aggregation": "eval"}])


def test_division_by_zero_and_zero_base():
    df = pd.DataFrame({"Day": pd.to_datetime(["2025-01-01", "2025-02-01", "2025-04-01"]), "Cost": [0., 5., 10.], "Units": [0, 0, 2]})
    run = runner(df)
    divide = {"column": "Cost", "aggregation": "mean", "operation": "divide", "second_column": "Units"}
    result = run("aggregate", metrics=[divide])
    assert result["table"].iloc[0, 0] == 5 and "dividing by zero" in result["notes"][0]
    growth = run("growth", metric={"column": "Cost", "aggregation": "sum"}, date_column="Day", time_grain="month")["table"]
    assert len(growth) == 4  # March is put back as zero
    assert growth["Growth %"].isna().tolist() == [True, True, False, True]
    with pytest.raises(ToolInputError):
        run("ratio", numerator={"column": "Cost", "aggregation": "sum"}, denominator={"column": "Units", "aggregation": "min"}, label="x")


def test_dataset_is_never_modified(run, sales):
    before = sales.copy()
    run("aggregate", metrics=[REVENUE], group_by=["Region"])
    run("outliers", column="Revenue")
    run("data_quality"), run("list_records", sort_by="Revenue", limit=3), run("summary_statistics", columns=["Revenue"], group_by="Region")
    pd.testing.assert_frame_equal(sales, before)
