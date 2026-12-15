"""Runs the real Streamlit app without a browser. The scripted model replaces only the LLM."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import utils.llm_config
from fake_llm import FakeLLM

APP = str(Path(__file__).resolve().parents[1] / "app.py")
CALL = ("aggregate", {"metrics": [{"column": "Revenue", "aggregation": "sum"}], "group_by": ["Product"], "sort": "highest_first"})


@pytest.fixture
def app(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "test")
    monkeypatch.setenv("LLM_PROVIDER", "huggingface")
    return AppTest.from_file(APP, default_timeout=60)


def test_overview_works_without_a_key(app, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "")
    app.run()
    app.toggle[0].set_value(True).run()
    assert not app.exception
    assert [m.value for m in app.metric] == ["3,016", "11", "30", "8"]
    assert app.chat_input[0].disabled and any("HF_TOKEN" in w.value for w in app.warning)


def test_question_to_report(app, monkeypatch):
    fake = {"answer": "Revenue was $5 [x](http://e.com).", "key_findings": ["Finding"], "recommendations": [{"action": "Act", "evidence": "Data"}]}
    monkeypatch.setattr(utils.llm_config, "get_llm", lambda provider: FakeLLM(
        [CALL], insights=fake, charts=[{"source": 1, "chart_type": "bar", "x": "Product", "y": "Revenue (sum)"}]))
    app.run()
    app.toggle[0].set_value(True).run()
    app.chat_input[0].set_value("Top products?").run()
    assert not app.exception
    assert len(app.session_state["analyses"]) == 1
    assert "df" not in app.session_state["analyses"][0]
    next(b for b in app.button if b.label == "Create PDF report").click().run()
    assert not app.exception
    assert app.session_state["analyses"][0]["report"]["pdf"].startswith(b"%PDF")

    # Changing the data starts a new conversation.
    app.checkbox[0].set_value(True).run()
    assert app.session_state["analyses"] == [] and app.metric[3].value == "0"
