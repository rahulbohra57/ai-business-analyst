import io

import pandas as pd
import pytest

from utils.data_loader import DataLoadError, load_dataset
from utils.data_profiler import column_table, describe_for_llm, profile_dataset


def test_sample_profile(sales):
    p = profile_dataset(sales)
    assert p["numeric"] == ["Quantity", "Unit Price", "Revenue"]
    assert p["dates"] == ["Order Date"]
    assert p["identifiers"] == ["Order ID", "Customer ID"]
    assert p["categorical"] == ["Customer Segment", "Product", "Category", "Region", "Sales Channel"]
    assert p["duplicates"] == 8
    assert p["missing_total"] == sales.isna().sum().sum() > 0
    assert len(column_table(sales, p)) == 11
    assert '"Revenue"' in describe_for_llm(sales, p)


def test_messy_csv():
    raw = "Datum;Amount;Zip;Pct; ;Pct\n13/01/2025;$1,200.50;01234;5%;x;1\n14/02/2025;(300);00501;7%;y;2\n".encode("cp1252")
    df, notes = load_dataset(raw, "messy.CSV")
    assert df["Datum"].tolist() == [pd.Timestamp("2025-01-13"), pd.Timestamp("2025-02-14")]
    assert df["Amount"].tolist() == [1200.5, -300]
    assert list(df.columns) == ["Datum", "Amount", "Zip", "Pct", "Column 5", "Pct.1"]
    assert any("day first" in n for n in notes)


def test_text_is_not_converted():
    df, notes = load_dataset(b"Model,Score\nA-100,1\nB 2000,2\n", "x.csv")
    assert df["Model"].tolist() == ["A-100", "B 2000"] and notes == []


def test_excel():
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer) as writer:
        pd.DataFrame({"a": [1]}).to_excel(writer, sheet_name="One", index=False)
        pd.DataFrame({"Hired": pd.to_datetime(["2024-01-01"]), "Pay": [5.5]}).to_excel(writer, sheet_name="Two", index=False)
    df, _ = load_dataset(buffer.getvalue(), "book.xlsx", "Two")
    assert profile_dataset(df)["dates"] == ["Hired"]


@pytest.mark.parametrize("content,name", [(b"", "a.csv"), (b"a,b\n", "a.csv"), (b"junk", "a.xlsx"), (b"x", "a.txt")])
def test_bad_files(content, name):
    with pytest.raises(DataLoadError):
        load_dataset(content, name)
