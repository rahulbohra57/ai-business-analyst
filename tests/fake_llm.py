"""A scripted stand-in for the LLM, so the workflow can be tested offline.

Everything else (tools, validation, charts, number checks, PDF) is the real code.
"""
import json

from langchain_core.messages import AIMessage


class FakeLLM:
    def __init__(self, calls=(), plan=None, charts=(), insights=None, second_round=(), fail_on=()):
        self.plan = {"can_answer": True, "objective": "Test question", "steps": ["Calculate"], **(plan or {})}
        self.rounds = [list(calls), list(second_round)]
        self.charts, self.fail_on, self.seen = list(charts), fail_on, []
        self.insights = insights if isinstance(insights, list) else [insights or {"answer": "See the results."}]

    def bind_tools(self, tools):
        return _ToolMode(self)

    def invoke(self, messages):
        system = messages[0].content
        for key, role in [("Plan how to answer", "analyst"), ("choose charts", "charts"), ("business consultant", "insights"), ("opening of a business report", "report")]:
            if key in system:
                break
        self.seen.append(role)
        if role in self.fail_on:
            return AIMessage("I am not JSON")
        reply = {"analyst": self.plan, "charts": {"charts": self.charts},
                 "insights": self.insights[min(self.seen.count("insights"), len(self.insights)) - 1],
                 "report": {"title": "Sales review", "executive_summary": "Sales were analysed. A false claim of $987,654,321 appears here."}}[role]
        return AIMessage(f"```json\n{json.dumps(reply)}\n```")


class _ToolMode:
    def __init__(self, parent):
        self.parent, self.round = parent, 0

    def invoke(self, messages):
        calls = self.parent.rounds[self.round] if self.round < 2 else []
        self.round += 1
        self.parent.seen.append("tools")
        return AIMessage("", tool_calls=[{"name": n, "args": a, "id": f"{self.round}-{i}", "type": "tool_call"} for i, (n, a) in enumerate(calls)])
