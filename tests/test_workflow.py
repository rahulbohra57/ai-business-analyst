import io
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pandas as pd
import pytest
from langchain_openai import ChatOpenAI

from agents.insights_agent import unsupported_numbers
from agents.visualization_agent import ChartError, ChartSpec, build_chart
from fake_llm import FakeLLM
from utils import llm_config
from utils.data_loader import load_dataset
from utils.data_profiler import profile_dataset
from workflow.graph import create_report, run_analysis

REVENUE = {"column": "Revenue", "aggregation": "sum"}
MONTH = {"date_column": "Order Date", "time_grain": "month"}


def analyse(df, llm, question="Test question"):
    events = list(run_analysis(question, df, profile_dataset(df), llm))
    return events[-1][1], [data for kind, data in events if kind == "progress"]


# ---------- the example questions, checked against plain Pandas ----------

def test_top_products(sales):
    llm = FakeLLM([("aggregate", {"metrics": [REVENUE], "group_by": ["Product"], "sort": "highest_first", "limit": 10})],
                  charts=[{"source": 1, "chart_type": "bar", "x": "Product", "y": "Revenue (sum)", "title": "Top products"}])
    state, progress = analyse(sales, llm)
    expected = sales.groupby("Product")["Revenue"].sum().nlargest(10)
    assert state["results"][0]["table"]["Product"].tolist() == list(expected.index)
    bar = state["charts"][0]["figure"].data[0]
    assert list(bar.x) == pytest.approx(list(expected)) and list(bar.y) == list(expected.index)
    assert progress == ["Understanding your question...", "Analysing the dataset...", "Executing data operations...",
                        "Generating visualizations...", "Identifying business insights...", "Preparing final response..."]
    assert "report" not in state


def test_best_month_and_growth(sales):
    llm = FakeLLM([("aggregate", {"metrics": [REVENUE], **MONTH}), ("growth", {"metric": REVENUE, **MONTH})],
                  charts=[{"source": 1, "chart_type": "line", "x": "Order Date (month)", "y": "Revenue (sum)"}])
    state, _ = analyse(sales, llm)
    monthly = sales.groupby(sales["Order Date"].dt.strftime("%Y-%m"))["Revenue"].sum()
    assert any(f"Highest Revenue (sum): {monthly.idxmax()} with {monthly.max():,.2f}" == f for f in state["results"][0]["facts"])
    assert list(state["charts"][0]["figure"].data[0].y) == pytest.approx(list(monthly))


def test_single_value_needs_no_chart(sales):
    llm = FakeLLM([("ratio", {"numerator": REVENUE, "denominator": {"column": "Order ID", "aggregation": "count_distinct"}, "label": "Average order value"})])
    state, _ = analyse(sales, llm)
    assert state["charts"] == [] and "charts" not in llm.seen
    assert state["results"][0]["table"]["Average order value"][0] == pytest.approx(sales["Revenue"].sum() / sales["Order ID"].nunique(), abs=1e-3)


def test_declining_products_and_segments(sales):
    llm = FakeLLM([("compare_trends", {"metric": REVENUE, "group_by": "Product", "date_column": "Order Date"}),
                   ("aggregate", {"metrics": [REVENUE], "group_by": ["Customer Segment"]})],
                  charts=[{"source": 1, "chart_type": "bar", "x": "Product", "y": "Change %"},
                          {"source": 2, "chart_type": "pie", "x": "Customer Segment", "y": "Revenue (sum)"}])
    state, _ = analyse(sales, llm)
    assert state["results"][0]["table"].iloc[0]["Product"] == "Wired Headphones"
    assert [c["type"] for c in state["charts"]] == ["bar", "pie"]


def test_correlation_heatmap(sales):
    llm = FakeLLM([("correlations", {})], charts=[{"source": 1, "chart_type": "heatmap"}])
    state, _ = analyse(sales, llm)
    heat = state["charts"][0]["figure"].data[0]
    assert heat.z.shape == (3, 3) and heat.zmin == -1
    assert any("does not show that one causes" in n for n in state["results"][0]["notes"])


# ---------- safety and error handling ----------

def test_rejected_call_gets_one_correction(sales):
    bad = ("aggregate", {"metrics": [{"column": "Profit", "aggregation": "sum"}]})
    good = ("aggregate", {"metrics": [REVENUE]})
    state, _ = analyse(sales, FakeLLM([bad, ("python_exec", {"code": "import os"})], second_round=[good]))
    entry = next(t for t in state["trace"] if t["agent"] == "Data Query Agent")
    assert len(state["results"]) == 1 and entry["status"] == "warning"
    assert "does not exist" in " ".join(entry["details"]) and "not an approved operation" in " ".join(entry["details"])


def test_no_valid_operation_stops_politely(sales):
    state, _ = analyse(sales, FakeLLM([("aggregate", {"metrics": []})]))
    assert "could not turn this question" in state["answer"] and "insights" not in state


def test_unanswerable_question(sales):
    llm = FakeLLM(plan={"can_answer": False, "reason": "There is no cost column, so profit cannot be calculated."})
    state, _ = analyse(sales, llm)
    assert state["answer"].startswith("There is no cost column") and llm.seen == ["analyst"]


def test_bad_chart_falls_back_and_never_stops_the_analysis(sales):
    calls = [("aggregate", {"metrics": [REVENUE], "group_by": ["Region"]})]
    state, _ = analyse(sales, FakeLLM(calls, charts=[{"source": 9, "chart_type": "bar"}, {"source": 0, "chart_type": "bar", "x": "Nope"}]))
    assert state["charts"][0]["type"] == "bar" and state["answer"] == "See the results."
    state, _ = analyse(sales, FakeLLM(calls, fail_on=["charts"]))
    assert len(state["charts"]) == 1


def test_crashing_chart_code_is_contained(sales, monkeypatch):
    monkeypatch.setattr("agents.visualization_agent.build_chart", lambda *a: 1 / 0)
    calls = [("aggregate", {"metrics": [REVENUE], "group_by": ["Region"]})]
    state, _ = analyse(sales, FakeLLM(calls, charts=[{"source": 1, "chart_type": "bar"}]))
    assert state["answer"] == "See the results." and state["trace"][2]["status"] == "error"


def test_insights_failure_keeps_calculated_facts(sales):
    state, _ = analyse(sales, FakeLLM([("aggregate", {"metrics": [REVENUE]})], fail_on=["insights"]))
    assert "calculations are complete" in state["answer"]
    assert f"{sales['Revenue'].sum():,.2f}" in state["insights"]["key_findings"][0]


def test_invented_numbers_are_removed(sales):
    total = f"{sales['Revenue'].sum():,.0f}"
    draft = {"answer": f"Total revenue is ${total}. Profit was $999,111.", "key_findings": ["Growth of 47.3% was reached.", "Revenue is healthy."],
             "recommendations": [{"action": "Expand", "evidence": "Margin of 61%"}, {"action": "Review", "evidence": f"Revenue of {total}"}]}
    llm = FakeLLM([("aggregate", {"metrics": [REVENUE]})], insights=[draft, draft])
    state, _ = analyse(sales, llm)
    assert llm.seen.count("insights") == 2
    assert state["answer"] == f"Total revenue is ${total}."
    assert state["insights"]["key_findings"] == ["Revenue is healthy."]
    assert [r["action"] for r in state["insights"]["recommendations"]] == ["Review"]


def test_shortened_table_does_not_claim_a_lowest_value(sales):
    call = ("aggregate", {"metrics": [REVENUE], "group_by": ["Product"], "sort": "highest_first", "limit": 10})
    state, _ = analyse(sales, FakeLLM([call]))
    assert [f.split(":")[0] for f in state["results"][0]["facts"]] == ["Highest Revenue (sum)"]
    state, _ = analyse(sales, FakeLLM([("aggregate", {"metrics": [REVENUE], "group_by": ["Region"]})]))
    assert not any("(missing)" in f for f in state["results"][0]["facts"])


def test_number_checker():
    evidence = "Product|Revenue\nA|1427493.25\nB|5|10\nGrowth -12.34 in 2025-07. Total 2,500.00"
    assert unsupported_numbers(["$1.43 million, 1,427,493 and 12.3%", "July 2025, 2025-07, top 3, Q4", "2.5k"], evidence) == []
    assert set(unsupported_numbers(["510", "$7", "2025-09", "1.5 million", "13.4%"], evidence)) == {"510", "$7", "2025-09", "1.5 million", "13.4%"}


# ---------- chart rules ----------

def table_result(table, tool="aggregate", notes=()):
    return {"title": "t", "tool": tool, "table": table, "notes": list(notes), "facts": []}


def test_all_raw_charts(sales):
    profile = profile_dataset(sales)
    for kind, columns in {"histogram": {"x": "Revenue"}, "box": {"x": "Region", "y": "Revenue"}, "scatter": {"x": "Quantity", "y": "Revenue", "color": "Category"}}.items():
        chart = build_chart(ChartSpec(source=0, chart_type=kind, **columns), [], sales, profile)
        assert chart["type"] == kind and chart["title"].endswith("(all records)")


def test_misleading_charts_are_corrected(sales):
    many = table_result(pd.DataFrame({"P": list("abcdefgh"), "Revenue (sum)": range(1, 9)}))
    averages = table_result(pd.DataFrame({"P": ["a", "b"], "Revenue (mean)": [1.0, 2.0]}))
    partial = table_result(pd.DataFrame({"P": ["a", "b"], "Revenue (sum)": [1.0, 2.0]}), notes=["Showing 2 of 9 groups."])
    for result in (many, averages, partial):
        spec = ChartSpec(source=1, chart_type="pie", x="P", y=result["table"].columns[1])
        assert build_chart(spec, [result], sales, {})["type"] == "bar"
    with pytest.raises(ChartError):
        build_chart(ChartSpec(source=1, chart_type="line", x="P", y="Revenue (sum)"), [many], sales, {})


# ---------- report, other datasets, provider errors ----------

def test_report_only_on_request(sales):
    llm = FakeLLM([("aggregate", {"metrics": [REVENUE], "group_by": ["Region"]})], plan={"wants_report": True},
                  insights={"answer": "Umlaut ü, ₹, − and × work.", "key_findings": ["A finding"], "recommendations": [{"action": "Do it", "evidence": "Data"}]})
    state, progress = analyse(sales, llm)
    assert state["report"]["pdf"].startswith(b"%PDF") and progress[-1] == "Generating the PDF report..."
    assert "987,654,321" not in state["report"]["summary"]


def test_report_without_chrome(sales, monkeypatch):
    state, _ = analyse(sales, FakeLLM([("aggregate", {"metrics": [REVENUE], "group_by": ["Region"]})],
                                      charts=[{"source": 1, "chart_type": "bar", "x": "Region", "y": "Revenue (sum)"}]))
    monkeypatch.setattr("utils.pdf_generator.pio.to_image", lambda *a, **k: 1 / 0)
    update = create_report(state)
    assert update["report"]["pdf"].startswith(b"%PDF") and "Charts were left out" in update["trace"][0]["details"][-1]


def test_unrelated_excel_dataset():
    buffer = io.BytesIO()
    pd.DataFrame({"employee_id": range(1, 41), "Dept": ["HR", "IT"] * 20, "Salary": [50000 + i * 10 for i in range(40)],
                  "Hired": pd.date_range("2020-01-01", periods=40, freq="MS")}).to_excel(buffer, index=False)
    df, _ = load_dataset(buffer.getvalue(), "hr.xlsx")
    llm = FakeLLM([("aggregate", {"metrics": [{"column": "salary", "aggregation": "mean"}], "group_by": ["dept"]})])
    state, _ = analyse(df, llm)
    assert dict(state["results"][0]["table"].iloc[:, :2].values) == {"IT": 50200, "HR": 50190}


def test_missing_key(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "")
    with pytest.raises(llm_config.LLMError, match="HF_TOKEN"):
        llm_config.get_llm("huggingface")


@pytest.mark.parametrize("code,message", [(401, "rejected the API key"), (402, "credits"), (404, "model was not found"), (413, "too large"), (429, "rate limit"), (500, "HTTP 500")])
def test_provider_errors_are_explained(sales, code, message):
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))  # unread data would reset the connection
            self.send_response(code)
            self.end_headers()
            self.wfile.write(b"{}")

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    llm = ChatOpenAI(model="m", api_key="k", base_url=f"http://127.0.0.1:{server.server_port}/v1", max_retries=0)
    state, _ = analyse(sales, llm)
    server.shutdown()
    assert message in state["answer"]


def test_provider_unreachable(sales):
    llm = ChatOpenAI(model="m", api_key="k", base_url="http://127.0.0.1:9/v1", max_retries=0)
    state, _ = analyse(sales, llm)
    assert "could not be reached" in state["answer"]
