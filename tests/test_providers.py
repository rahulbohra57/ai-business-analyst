"""Sends real HTTP requests in each provider's format to a local stub server."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from utils import llm_config
from utils.data_profiler import profile_dataset
from workflow.graph import run_analysis

BAD = {"metrics": [{"column": "Profit", "aggregation": "sum"}]}
GOOD = {"metrics": [{"column": "Revenue", "aggregation": "sum"}], "limit": None}


def reply_for(body: dict, tool_rounds: int):
    """Decide what the stub model says: text, or a tool call that is wrong the first time."""
    if body.get("tools"):
        return None, BAD if tool_rounds == 0 else GOOD
    prompt = json.dumps(body)
    if "Plan how to answer" in prompt:
        return {"can_answer": True, "objective": "Total revenue", "steps": ["Sum revenue"]}, None
    return {"answer": "Done."}, None


def chat_format(text, arguments):
    message = {"role": "assistant", "content": text}
    if arguments:
        message["tool_calls"] = [{"id": "c1", "type": "function", "function": {"name": "aggregate", "arguments": json.dumps(arguments)}}]
    return {"id": "1", "object": "chat.completion", "created": 1, "model": "m", "choices": [{"index": 0, "message": message, "finish_reason": "stop"}]}


def responses_format(text, arguments):
    output = [{"type": "reasoning", "id": "rs_1", "summary": []}]
    if arguments:
        output.append({"type": "function_call", "id": "fc_1", "call_id": "c1", "name": "aggregate", "arguments": json.dumps(arguments), "status": "completed"})
    else:
        output.append({"type": "message", "id": "msg_1", "role": "assistant", "status": "completed", "content": [{"type": "output_text", "text": text, "annotations": []}]})
    return {"id": "resp_1", "object": "response", "created_at": 1, "model": "m", "status": "completed", "output": output,
            "parallel_tool_calls": True, "tool_choice": "auto", "tools": []}


@pytest.mark.parametrize("provider,path,build", [("huggingface", "/v1/chat/completions", chat_format), ("groq", "/v1/chat/completions", chat_format), ("openai", "/v1/responses", responses_format)])
def test_full_analysis_over_http(sales, monkeypatch, provider, path, build):
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            rounds = sum(bool(b.get("tools")) for _, b in requests)
            requests.append((self.path, body))
            data, arguments = reply_for(body, rounds)
            payload = json.dumps(build(json.dumps(data) if data else "", arguments)).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}/v1"
    monkeypatch.setenv("HF_TOKEN", "k")
    monkeypatch.setenv("OPENAI_API_KEY", "k")
    monkeypatch.setenv("GROQ_API_KEY", "k")
    real = llm_config.ChatOpenAI
    monkeypatch.setattr(llm_config, "ChatOpenAI", lambda **options: real(**{**options, "base_url": url}))

    state = list(run_analysis("Total revenue?", sales, profile_dataset(sales), llm_config.get_llm(provider)))[-1][1]
    server.shutdown()
    assert state["answer"] == "Done."
    assert state["results"][0]["table"].iloc[0, 0] == pytest.approx(sales["Revenue"].sum())
    assert {p for p, _ in requests} == {path}
    assert "Rejected: Column 'Profit' does not exist" in json.dumps(requests[2][1])  # the correction reached the model


def test_groq_configuration(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "k")
    monkeypatch.delenv("GROQ_MODEL", raising=False)
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    assert llm_config.default_provider() == "groq"
    llm = llm_config.get_llm("groq")
    assert llm.openai_api_base == "https://api.groq.com/openai/v1"
    assert llm.model_name == "openai/gpt-oss-120b"
    assert llm.max_retries >= 5  # the free plan's per-minute token limit is often reached within one question


def test_groq_missing_key(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "")
    with pytest.raises(llm_config.LLMError, match="GROQ_API_KEY"):
        llm_config.get_llm("groq")
