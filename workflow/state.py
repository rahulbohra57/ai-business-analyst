"""The shared state that travels through the graph. Each agent reads it and returns only its own updates."""
import operator
from typing import Annotated, Any, TypedDict

import pandas as pd
from langgraph.config import get_stream_writer


class AnalystState(TypedDict, total=False):
    # Input
    question: str
    df: pd.DataFrame
    profile: dict
    llm: Any
    history: list[dict]          # earlier {"question", "answer"} pairs, for follow-up questions

    # One section per agent
    plan: dict                   # Data Analyst Agent
    results: list[dict]          # Data Query Agent: {"title", "tool", "arguments", "table", "notes", "facts"}
    charts: list[dict]           # Visualization Agent: {"title", "type", "figure"}
    insights: dict               # Business Insights Agent
    report: dict                 # Report Generator Agent: {"title", "summary", "pdf"}

    # Output and bookkeeping
    answer: str
    stop_reason: str             # set when the workflow has to end early
    trace: Annotated[list[dict], operator.add]   # execution log shown to the user


def log(agent: str, summary: str, details: list[str] | None = None, status: str = "ok") -> dict:
    """One entry of the execution log. Status is ok, warning or error."""
    return {"agent": agent, "summary": summary, "details": details or [], "status": status}


def notify(message: str) -> None:
    """Tell the UI what is happening right now (does nothing when an agent runs outside the graph)."""
    try:
        get_stream_writer()(message)
    except RuntimeError:
        pass
