"""AI Autonomous Business Analyst: the Streamlit user interface.

This file only handles display and user input. The analysis itself lives in
workflow/graph.py and the agents it connects.
"""
import hashlib
from pathlib import Path

import pandas as pd
import streamlit as st

from utils.data_loader import DataLoadError, list_excel_sheets, load_dataset
from utils.data_profiler import column_table, profile_dataset
from utils.llm_config import PROVIDERS, LLMError, default_provider, get_llm, provider_status
from workflow.graph import create_report, run_analysis

SAMPLE_FILE = Path(__file__).parent / "sample_data" / "sales_data.csv"
STATUS_ICONS = {"ok": ":material/check_circle:", "warning": ":material/warning:", "error": ":material/error:"}
EXAMPLES = [
    "What are the top 10 products by revenue?",
    "Which month generated the highest revenue?",
    "Which products have declining sales?",
    "What are the major business problems in this dataset?",
]


def main() -> None:
    st.set_page_config(page_title="AI Business Analyst", page_icon=":material/query_stats:", layout="wide")
    st.session_state.setdefault("analyses", [])

    df, provider = sidebar()
    if df is None:
        welcome()
        return

    profile = profile_dataset(df)
    overview, analyst, visualizations, insights = st.tabs(
        [":material/table_chart: Overview", ":material/forum: AI Analyst", ":material/bar_chart: Visualizations", ":material/lightbulb: Business Insights"])
    with overview:
        overview_tab(df, profile)
    with analyst:
        analyst_tab(df, profile, provider)
    with visualizations:
        visualizations_tab()
    with insights:
        insights_tab(df, profile, provider)


# ---------- sidebar ----------

@st.cache_data(show_spinner="Reading the dataset...", max_entries=5)
def read_dataset(content: bytes, filename: str, sheet: str | None):
    return load_dataset(content, filename, sheet)


def sidebar() -> tuple[pd.DataFrame | None, str]:
    with st.sidebar:
        st.title(":material/query_stats: AI Business Analyst")

        st.subheader("Dataset")
        df = choose_dataset()

        st.subheader("AI model")
        names = list(PROVIDERS)
        provider = st.selectbox("Provider", names, index=names.index(default_provider()), format_func=lambda p: PROVIDERS[p]["label"])
        status = provider_status(provider)
        if status["configured"]:
            st.success(f"{status['key_name']} found", icon=":material/check_circle:")
            st.caption(f"Model: {status['model']}")
        else:
            st.warning(f"{status['key_name']} is missing. Add it to the .env file and restart the app.", icon=":material/key_off:")

        st.divider()
        if st.button("Clear conversation", icon=":material/delete_sweep:", width="stretch", disabled=not st.session_state.analyses):
            st.session_state.analyses = []
            st.rerun()
    return df, provider


def choose_dataset() -> pd.DataFrame | None:
    upload = st.file_uploader("Upload a CSV or Excel file", type=["csv", "xlsx"])
    use_sample = st.toggle("Use the sample sales data", disabled=upload is not None)
    if upload is not None:
        content, filename = upload.getvalue(), upload.name
    elif use_sample:
        content, filename = SAMPLE_FILE.read_bytes(), SAMPLE_FILE.name
    else:
        return None

    try:
        sheet = None
        if filename.lower().endswith(".xlsx"):
            sheets = list_excel_sheets(content)
            sheet = st.selectbox("Sheet", sheets) if len(sheets) > 1 else sheets[0]
        df, notes = read_dataset(content, filename, sheet)
    except DataLoadError as error:
        st.error(str(error))
        return None

    duplicates = int(df.duplicated().sum())
    skip_duplicates = bool(duplicates) and st.checkbox(f"Ignore {duplicates:,} duplicate row(s)", help="Exact copies of another row. They are included in all totals unless you tick this.")
    if skip_duplicates:
        df = df.drop_duplicates().reset_index(drop=True)

    # Earlier answers would be wrong for different data, so start a new conversation.
    fingerprint = hashlib.sha256(content).hexdigest() + f"{sheet}{skip_duplicates}"
    if st.session_state.get("dataset") != fingerprint:
        st.session_state.dataset = fingerprint
        st.session_state.analyses = []

    st.caption(f"**{filename}**  \n{len(df):,} rows, {len(df.columns)} columns")
    if notes:
        with st.expander("Automatic conversions"):
            for note in notes:
                st.caption(safe(note))
    return df


def welcome() -> None:
    st.header("Ask questions about your business data")
    st.write("Upload a CSV or Excel file in the sidebar, or switch on the sample sales data. "
             "Five AI agents then plan the analysis, run the calculations, draw charts, explain the results and write a report.")
    st.info("Column names, example values and calculated results are sent to the AI provider you select, including up to 50 "
            "individual records when a question needs them. The file itself is not sent.", icon=":material/lock:")


# ---------- Overview ----------

def overview_tab(df: pd.DataFrame, profile: dict) -> None:
    for column, (label, value) in zip(st.columns(4), [("Total records", profile["rows"]), ("Total columns", profile["columns"]),
                                                      ("Missing values", profile["missing_total"]), ("Duplicate records", profile["duplicates"])]):
        column.metric(label, f"{value:,}", border=True)

    st.subheader("Dataset preview")
    whole_days = [c for c in profile["dates"] if (df[c].dropna() == df[c].dropna().dt.normalize()).all()]
    st.dataframe(df.head(100), hide_index=True, width="stretch", height=280,
                 column_config={c: st.column_config.DateColumn(format="YYYY-MM-DD") for c in whole_days})
    if len(df) > 100:
        st.caption(f"First 100 of {len(df):,} rows")

    st.subheader("Columns")
    st.dataframe(column_table(df, profile), hide_index=True, width="stretch")
    for name, dates in profile["date_ranges"].items():
        st.caption(safe(f"{name} covers {dates}"))

    if profile["numeric"]:
        st.subheader("Descriptive statistics")
        st.dataframe(df[profile["numeric"]].astype(float).describe().T.round(2), width="stretch")


# ---------- AI Analyst ----------

def analyst_tab(df: pd.DataFrame, profile: dict, provider: str) -> None:
    ready = provider_status(provider)["configured"]
    if not ready:
        st.warning(f"Questions need an AI model. Add {PROVIDERS[provider]['key']} to the .env file and restart the app. "
                   "The Overview tab works without it.", icon=":material/key_off:")

    example = None
    if ready and not st.session_state.analyses:
        st.write("Ask a question in your own words, or start with an example:")
        for position, question in enumerate(EXAMPLES):
            if st.button(question, key=f"example-{position}"):
                example = question

    for number, analysis in enumerate(st.session_state.analyses):
        show_analysis(analysis, number)

    current = st.container()  # the running analysis appears above the input field
    question = st.chat_input("Ask a question about your data", disabled=not ready) or example
    if question:
        with current:
            run_question(question, df, profile, provider)


def run_question(question: str, df: pd.DataFrame, profile: dict, provider: str) -> None:
    with st.chat_message("user"):
        st.markdown(safe(question))
    history = [{"question": a["question"], "answer": a["answer"]} for a in st.session_state.analyses]
    with st.chat_message("assistant"), st.status("Starting...", expanded=True) as status:
        try:
            for kind, data in run_analysis(question, df, profile, get_llm(provider), history):
                if kind == "progress":
                    status.update(label=data)
                    st.write(data)
                else:
                    final = data
        except LLMError as error:
            status.update(label="The analysis could not start", state="error")
            st.error(str(error))
            return
    # Keep the results but not the dataset or the LLM client.
    st.session_state.analyses.append({k: v for k, v in final.items() if k not in ("df", "llm", "history")})
    st.rerun()


def show_analysis(analysis: dict, number: int) -> None:
    with st.chat_message("user"):
        st.markdown(safe(analysis["question"]))
    with st.chat_message("assistant"):
        if analysis.get("stop_reason"):
            st.warning(safe(analysis["answer"]))
        else:
            st.markdown(safe(analysis["answer"]))
        for position, chart in enumerate(analysis.get("charts", [])[:1]):
            st.plotly_chart(chart["figure"], theme=None, width="stretch", key=f"chat-{number}-{position}")
        more = len(analysis.get("charts", [])) - 1
        if more > 0:
            st.caption(f"{more} more chart(s) in the Visualizations tab")
        if analysis.get("report"):
            download_button(analysis, f"chat-report-{number}")
        with st.expander("How this answer was produced"):
            show_execution(analysis)


def show_execution(analysis: dict) -> None:
    """The plan, each agent's work and the intermediate tables."""
    for entry in analysis["trace"]:
        st.markdown(f"{STATUS_ICONS[entry['status']]} **{entry['agent']}**: {safe(entry['summary'])}")
        for detail in entry["details"]:
            st.caption(safe(detail))
    for number, result in enumerate(analysis.get("results", []), 1):
        st.markdown(f"**Result {number}: {safe(result['title'])}**")
        st.dataframe(result["table"], hide_index=True, width="stretch")
        for note in result["notes"]:
            st.caption(safe(note))


# ---------- Visualizations and Business Insights ----------

def choose_analysis(key: str) -> dict | None:
    """Let the user pick one of the finished analyses, newest first."""
    finished = [a for a in st.session_state.analyses if a.get("insights")]
    if not finished:
        st.info("Ask a question in the AI Analyst tab first. The results will appear here.", icon=":material/forum:")
        return None
    order = list(range(len(finished)))[::-1]
    # The key includes the count, so a new analysis is selected automatically.
    chosen = st.selectbox("Analysis", order, format_func=lambda i: finished[i]["question"], key=f"{key}-{len(finished)}")
    return finished[chosen]


def visualizations_tab() -> None:
    analysis = choose_analysis("charts")
    if analysis is None:
        return
    charts = analysis.get("charts", [])
    if not charts:
        st.info("This analysis has no charts, because none was needed or none could be drawn reliably.")
        return
    selected = list(range(len(charts)))
    if len(charts) > 1:
        view = st.selectbox("Show", [None, *selected], format_func=lambda i: "All charts" if i is None else charts[i]["title"])
        selected = selected if view is None else [view]
    for position in selected:
        with st.container(border=True):
            st.plotly_chart(charts[position]["figure"], theme=None, width="stretch", key=f"chart-{analysis['question']}-{position}")


def insights_tab(df: pd.DataFrame, profile: dict, provider: str) -> None:
    analysis = choose_analysis("insights")
    if analysis is None:
        return
    insights = analysis["insights"]
    st.markdown(safe(insights["answer"]))

    left, right = st.columns(2)
    show_list(left, "Key findings", insights["key_findings"])
    show_list(right, "Important trends", insights["trends"])
    show_list(left, "Anomalies", insights["anomalies"])
    show_list(right, "Possible business problems", insights["problems"])

    if insights["recommendations"]:
        st.subheader("Recommendations")
        for number, item in enumerate(insights["recommendations"], 1):
            with st.container(border=True):
                st.markdown(f"**{number}. {safe(item['action'])}**")
                st.caption(f"Evidence: {safe(item['evidence'])}")
    show_list(st, "Limitations", insights["limitations"])

    st.divider()
    if analysis.get("report"):
        download_button(analysis, "insights-report")
    elif st.button("Create PDF report", icon=":material/picture_as_pdf:", type="primary"):
        with st.spinner("Creating the report..."):
            try:
                update = create_report({**analysis, "df": df, "profile": profile, "llm": get_llm(provider)})
            except LLMError as error:
                st.error(str(error))
                return
        analysis["trace"] = analysis["trace"] + update["trace"]
        if "report" not in update:
            st.error("The report could not be created. " + safe(" ".join(update["trace"][0]["details"])))
            return
        analysis["report"] = update["report"]
        st.rerun()


def show_list(area, title: str, items: list[str]) -> None:
    if items:
        area.subheader(title)
        area.markdown("\n".join(f"- {safe(item)}" for item in items))


def download_button(analysis: dict, key: str) -> None:
    st.download_button("Download PDF report", analysis["report"]["pdf"], "business_report.pdf", "application/pdf",
                       icon=":material/download:", type="primary", key=key, on_click="ignore")


def safe(text: str) -> str:
    """Escape characters that Markdown would turn into formulas, strikethrough, links or images."""
    for character in "\\$~[]*_`":
        text = str(text).replace(character, "\\" + character)
    return text


if __name__ == "__main__":
    main()
