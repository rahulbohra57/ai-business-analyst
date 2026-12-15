"""Connects the agents with LangGraph.

START -> analyst -> query -> visualization -> insights -> final_response -> (report) -> END
            |         |                                         ^
            +---------+--- cannot continue ---------------------+
"""
import logging
from collections.abc import Callable, Iterator

from langgraph.graph import END, START, StateGraph

from agents import analyst_agent, insights_agent, query_agent, report_agent, visualization_agent
from utils.llm_config import LLMError
from workflow.state import AnalystState, log, notify

logger = logging.getLogger(__name__)


def _safe(name: str, agent: Callable, required: bool) -> Callable:
    """Catch failures of one agent. Only a required agent ends the workflow early."""
    def node(state: AnalystState) -> dict:
        try:
            return agent(state)
        except LLMError as error:
            message = str(error)
        except Exception:
            logger.exception("%s failed", name)
            message = f"The {name} ran into an unexpected problem."
        update: dict = {"trace": [log(name, "This step failed.", [message], "error")]}
        if required:
            update["stop_reason"] = message
        return update
    return node


def final_response(state: AnalystState) -> dict:
    notify("Preparing final response...")
    if state.get("stop_reason"):
        return {"answer": state["stop_reason"]}
    return {"answer": state["insights"]["answer"]}


def _continue_or_stop(next_node: str) -> Callable:
    return lambda state: "final_response" if state.get("stop_reason") else next_node


def _report_or_end(state: AnalystState) -> str:
    wanted = state.get("plan", {}).get("wants_report") and not state.get("stop_reason")
    return "report_agent" if wanted else END


def build_graph():
    graph = StateGraph(AnalystState)
    graph.add_node("analyst_agent", _safe(analyst_agent.NAME, analyst_agent.analyst_agent, required=True))
    graph.add_node("query_agent", _safe(query_agent.NAME, query_agent.query_agent, required=True))
    graph.add_node("visualization_agent", _safe(visualization_agent.NAME, visualization_agent.visualization_agent, required=False))
    graph.add_node("insights_agent", _safe(insights_agent.NAME, insights_agent.insights_agent, required=True))
    graph.add_node("final_response", final_response)
    graph.add_node("report_agent", _safe(report_agent.NAME, report_agent.report_agent, required=False))

    graph.add_edge(START, "analyst_agent")
    graph.add_conditional_edges("analyst_agent", _continue_or_stop("query_agent"), ["query_agent", "final_response"])
    graph.add_conditional_edges("query_agent", _continue_or_stop("visualization_agent"), ["visualization_agent", "final_response"])
    graph.add_edge("visualization_agent", "insights_agent")
    graph.add_edge("insights_agent", "final_response")
    graph.add_conditional_edges("final_response", _report_or_end, ["report_agent", END])
    graph.add_edge("report_agent", END)
    return graph.compile()


GRAPH = build_graph()


def run_analysis(question: str, df, profile: dict, llm, history: list[dict] | None = None) -> Iterator[tuple[str, object]]:
    """Yield ("progress", message) while agents work, then ("state", final_state)."""
    state: AnalystState = {"question": question, "df": df, "profile": profile, "llm": llm, "history": history or [], "trace": []}
    for mode, data in GRAPH.stream(state, stream_mode=["custom", "values"]):
        if mode == "custom":
            yield "progress", data
        else:
            state = data
    yield "state", state


def create_report(state: AnalystState) -> dict:
    """Run only the Report Generator on a finished analysis (used by the report button)."""
    return _safe(report_agent.NAME, report_agent.report_agent, required=False)(state)
