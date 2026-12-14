import json
import os
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

import openai
import pytest
from textual.widgets import RichLog, Static

from litecode_agent.agents.default import DefaultAgent
from litecode_agent.agents.interactive import InteractiveAgent
from litecode_agent.environments.local import LocalEnvironment
from litecode_agent.environments.sandbox import SandboxEnvironment
from litecode_agent.exceptions import FormatError, OutputTruncated, TimeExceeded, UserInterruption
from litecode_agent.models import GLOBAL_MODEL_STATS, get_model
from litecode_agent.models.openai_response_model import OpenAIResponseModel, ResponseFailure
from litecode_agent.run.benchmarks.harness_worker import litecode_usage
from litecode_agent.terminal.screen import ConversationScreen, TaskInput
from litecode_agent.tools import ToolCall, ToolRegistry, get_tools


@pytest.fixture
def sdk_server():
    calls = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            calls.append((body, self.headers["Authorization"]))
            for index, item in enumerate(body["input"]):
                if item.get("type") in {"reasoning", "function_call"} and "status" in item:
                    self.send_response(400)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(json.dumps({"error": {"message": f"Unknown parameter: 'input[{index}].status'.",
                                                          "type": "invalid_request_error", "code": "unknown_parameter"}}).encode())
                    return
            if body["model"] in {"retry", "retry-always", "context"} and (body["model"] != "retry" or len(calls) == 1):
                self.send_response(400 if body["model"] == "context" else 429)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps({"error": {"message": "rejected", "type": "invalid_request_error",
                                           "code": "context_length_exceeded" if body["model"] == "context" else "rate_limit_exceeded"}}).encode())
                return
            self.send_response(401 if self.path.startswith("/bad") else 200)
            streaming = body.get("stream")
            self.send_header("Content-Type", "text/event-stream" if streaming else "application/json")
            self.end_headers()
            if self.path.startswith("/bad"):
                self.wfile.write(json.dumps({"error": {"message": "Denied", "type": "authentication_error"}}).encode())
                return
            output = [{"type": "message", "id": "msg_one", "role": "assistant", "status": "completed", "phase": "final_answer",
                       "content": [{"type": "output_text", "text": "done", "annotations": []}]}]
            if body["model"] == "explorer" and "alpha" in json.dumps(body["input"]):
                time.sleep(0.8)
            if body["model"] in {"tool", "compact-tool", "failed-tool", "filtered-tool"} and not any(item.get("type") == "function_call_output" for item in body["input"]):
                output = [{"type": "function_call", "id": "fc_one", "call_id": "call_one", "name": "read_file",
                           "arguments": '{"path":"example.py"}', "status": "completed"}]
            if body["model"] == "xml":
                output[0]["content"][0]["text"] = '<function=read_file>{"path":"example.py"}</function>'
            title_request = "You name coding sessions" in json.dumps(body["input"])
            if body["model"] == "empty-title" and title_request:
                output = []
            if body["model"].startswith("compact"):
                output.insert(0, {"type": "reasoning", "id": "rs_one", "summary": [], "encrypted_content": "encrypted-reasoning", "status": None})
            response = {"id": "resp_one", "object": "response", "created_at": 1, "status": "completed",
                        "model": "gpt-6-sol" if body["model"] == "alias" else body["model"], "output": output,
                        "usage": {"input_tokens": 30, "output_tokens": 8, "total_tokens": 38,
                                  "input_tokens_details": {"cached_tokens": 10},
                                  "output_tokens_details": {"reasoning_tokens": 3}}}
            if body["model"] in {"failed", "failed-tool"}:
                response.update(status="failed", error={"code": "subscription_sharing_usage_limit_exceeded", "message": "limit"})
            if body["model"] == "filtered-tool":
                response.update(status="incomplete", incomplete_details={"reason": "content_filter"})
            if body["model"] == "incomplete" or (body["model"] == "incomplete-title" and title_request):
                response.update(status="incomplete", incomplete_details={"reason": "max_output_tokens"})
            if not streaming:
                self.wfile.write(json.dumps(response).encode())
                return
            if body["model"] == "preview":
                for index, delta in enumerate(["Live ", "中文"]):
                    event = {
                        "type": "response.output_text.delta",
                        "delta": delta,
                        "sequence_number": index,
                        "item_id": "msg_one",
                        "output_index": 0,
                        "content_index": 0,
                        "logprobs": [],
                    }
                    self.wfile.write(("data: " + json.dumps(event) + "\n\n").encode())
                self.wfile.flush()
                time.sleep(0.6)
            if body["model"].startswith("compact"):
                for index in reversed(range(len(output))):
                    self.wfile.write(("data: " + json.dumps({"type": "response.output_item.done", "output_index": index,
                                                          "item": output[index], "sequence_number": index}) + "\n\n").encode())
                response["output"] = []
            if body["model"] not in {"broken", "compact-broken"}:
                self.wfile.write(("data: " + json.dumps({"type": "response." + response["status"],
                                                      "response": response, "sequence_number": 0}) + "\n\n").encode())
            self.wfile.write(b"data: [DONE]\n\n")

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    original = os.environ.get("LITECODE_SDK_TEST_KEY")
    os.environ["LITECODE_SDK_TEST_KEY"] = "sdk-secret"
    try:
        yield f"http://127.0.0.1:{server.server_port}", calls
    finally:
        if original is None:
            os.environ.pop("LITECODE_SDK_TEST_KEY")
        else:
            os.environ["LITECODE_SDK_TEST_KEY"] = original
        server.shutdown()
        server.server_close()
        thread.join()


def sdk_model(base, name="test", **kwargs):
    return OpenAIResponseModel(model_name=name, base_url=base, auth={"api_key_env": "LITECODE_SDK_TEST_KEY"}, **kwargs)


@pytest.mark.parametrize(("streaming",), [(False,), (True,)])  # noqa: PT006
def test_sdk_tool_roundtrip_usage_restore_and_secret_exclusion(sdk_server, streaming):
    base, calls = sdk_server
    model = sdk_model(base, "tool", model_kwargs={"stream": streaming, "store": False})
    first = model.query([{"role": "user", "content": "read"}], tools=ToolRegistry([]))
    assert first["extra"]["actions"][0]["name"] == "read_file"
    assert model.query([first, *model.format_observation_messages(first, [{"output": "contents", "returncode": 0, "exception_info": ""}])], tools=ToolRegistry([]))["output"][0]["content"][0]["text"] == "done"
    assert model.request_events[0]["usage"] == {"input_tokens": 30, "output_tokens": 8, "reasoning_tokens": 3,
                                              "cache_read_tokens": 10, "cache_write_tokens": None}
    assert len(calls) == 2 and all(call[1] == "Bearer sdk-secret" for call in calls)
    assert all(call[0]["store"] is False for call in calls)
    assert "sdk-secret" not in json.dumps(model.serialize())
    restored = sdk_model(base)
    restored.restore_runtime(model.serialize())
    restored.query([{"role": "user", "content": "again"}], tools=ToolRegistry([]))
    assert restored.request_events[-1]["query"] == 3
    stats = litecode_usage(restored.serialize() | {"info": {"model_stats": {"api_calls": 3, "instance_cost": 0, "cost_complete": False}}})
    assert stats["input_tokens"] == 90 and stats["cost_usd"] is None and stats["usage_complete"]


def test_sdk_failures_deadline_and_rejected_usage(sdk_server):
    base, calls = sdk_server
    with pytest.raises(openai.AuthenticationError):
        sdk_model(base + "/bad").query([])
    assert len(calls) == 1
    for name in ("failed", "broken"):
        model = sdk_model(base, name, model_kwargs={"stream": True})
        with pytest.raises(ResponseFailure):
            model.query([])
        assert len(model.request_events) == 1 and model.request_events[0]["status"] == "failed"
        if name == "failed":
            assert model.request_events[0]["usage"]["input_tokens"] == 30
    model = sdk_model(base, "xml")
    with pytest.raises(FormatError):
        model.query([])
    assert model.request_events[0]["validation"] == "rejected" and model.request_events[0]["usage"]["input_tokens"] == 30
    with pytest.raises(TimeExceeded):
        model.query([], request_deadline=time.monotonic() - 1)
    assert len(model.request_events) == 1


def test_sdk_agent_and_unknown_cost_state(sdk_server, tmp_path):
    base, _ = sdk_server
    agent = DefaultAgent(sdk_model(base), LocalEnvironment(cwd=str(tmp_path)), tools=ToolRegistry([]),
                         system_template="system", instance_template="{{task}}", cost_limit=0)
    agent.run("hello")
    assert agent.messages[-1]["extra"]["exit_status"] == "Answered"
    assert not agent.cost_complete and "unknown" in agent.display_cost
    assert agent.serialize()["info"]["model_stats"]["cost_usd"] is None
    restored = DefaultAgent(sdk_model(base), LocalEnvironment(cwd=str(tmp_path)), tools=ToolRegistry([]),
                            system_template="system", instance_template="{{task}}")
    restored.restore_session(agent.serialize())
    assert restored.model.query_number == 1 and not restored.cost_complete
    priced = sdk_model(base, input_price_per_million=1, output_price_per_million=2)
    assert priced.query([])["extra"]["cost"] == pytest.approx(46 / 1_000_000)


def test_oauth_configuration_cannot_redirect_credentials():
    model = get_model(config={"model_class": "openai_response", "model_name": "test", "auth": {"type": "chatgpt"}})
    assert not model.cost_known and model.serialize()["info"]["config"]["model"]["auth"]["profile"] == "default"
    with pytest.raises(ValueError, match="official"):
        OpenAIResponseModel(model_name="test", auth={"type": "chatgpt"}, base_url="http://localhost")
    with pytest.raises(ValueError, match="credentials"):
        OpenAIResponseModel(model_name="test", model_kwargs={"api_key": "secret"})


def test_switching_connections_does_not_inherit_account_credentials(tmp_path):
    from litecode_agent.models.litellm_model import LitellmModel

    original = OpenAIResponseModel(model_name="test", auth={"type": "chatgpt", "profile": "work"})
    original.restore_runtime({"model_requests": [{"query": 4, "status": "completed"}]})
    agent = InteractiveAgent(original, LocalEnvironment(cwd=str(tmp_path)), system_template="system",
                             instance_template="{{task}}", model_options={
                                 "api": {"model_name": "openai/gpt-4.1", "model_class": "litellm", "api_key_env": "TEST_API"},
                                 "invalid": {"model_name": "test", "model_class": "openai_response",
                                             "auth": {"type": "chatgpt"}, "base_url": "http://localhost"},
                             })
    agent.messages = [{"role": "user", "content": "preserve history"}]
    assert agent.handle_command("/model api") == "/model" and isinstance(agent.model, LitellmModel)
    assert agent.model.config.auth is None and agent.model.config.api_key_env == "TEST_API"
    assert agent.model.query_number == 4 and agent.messages[0]["content"] == "preserve history"
    selected = agent.model
    assert agent.handle_command("/model invalid") == "" and agent.model is selected
    dispatched = []
    agent.auth_handler = lambda action, profile: dispatched.append((action, profile))
    assert agent.handle_command("/login work") == "" and dispatched == [("login", "work")]
    assert agent.n_calls == 0 and len(agent.messages) == 1


def test_global_limit_blocks_another_request_before_it_reaches_the_server(sdk_server, reset_global_stats):
    base, calls = sdk_server
    model = sdk_model(base)
    previous_limit = GLOBAL_MODEL_STATS.call_limit
    GLOBAL_MODEL_STATS.call_limit = 1
    try:
        assert model.query([])["status"] == "completed"
        with pytest.raises(RuntimeError, match="Global cost/call limit exceeded"):
            model.query([])
        assert len(calls) == len(model.request_events) == GLOBAL_MODEL_STATS.n_calls == 1
    finally:
        GLOBAL_MODEL_STATS.call_limit = previous_limit


def test_retry_is_owned_by_runtime_and_failed_attempts_remain_unknown(sdk_server):
    base, calls = sdk_server
    model = sdk_model(base, "retry")
    assert model.query([])["status"] == "completed"
    assert len(calls) == 2 and [event["attempt"] for event in model.request_events] == [1, 2]
    assert model.request_events[0]["http_status"] == 429 and model.request_events[1]["status"] == "completed"
    stats = litecode_usage(model.serialize() | {"info": {"model_stats": {"api_calls": 1}}})
    assert not stats["usage_complete"] and stats["input_tokens"] is None and stats["reported_input_tokens"] == 30


def test_stream_cancellation_truncation_and_context_errors(sdk_server, tmp_path):
    base, calls = sdk_server
    model = sdk_model(base, "incomplete", model_kwargs={"stream": True})
    with pytest.raises(OutputTruncated) as truncated:
        model.query([])
    assert truncated.value.messages[0]["extra"]["response"]["usage"]["input_tokens"] == 30
    assert not truncated.value.messages[0]["extra"]["cost_known"]
    checks = []

    def cancel_during_stream():
        checks.append(True)
        if len(checks) == 2:
            raise UserInterruption({"role": "exit", "content": "cancel", "extra": {"exit_status": "UserInterruption"}})

    model.set_interrupt_check(cancel_during_stream)
    with pytest.raises(UserInterruption):
        model.query([])
    assert len(calls) == 2 and model.request_events[-1]["error_type"] == "UserInterruption"
    agent = DefaultAgent(sdk_model(base, "context"), LocalEnvironment(cwd=str(tmp_path)),
                         system_template="system", instance_template="{{task}}", cost_limit=0)
    assert agent.run("task")["exit_status"] == "ContextBudgetExceeded"
    assert agent.messages[-1]["extra"]["source"] == "provider"


@pytest.mark.parametrize(("model_name", "streaming"), [("tool", False), ("compact-tool", True)])
def test_real_tool_execution_with_official_sdk(sdk_server, tmp_path, model_name, streaming):
    from litecode_agent.config import get_config_from_spec
    from litecode_agent.tools import get_tools

    base, calls = sdk_server
    (tmp_path / "example.py").write_text("print('example')\n")
    settings = get_config_from_spec("litecode.yaml")["model"]
    settings["model_kwargs"]["stream"] = streaming
    agent = DefaultAgent(sdk_model(base, model_name, **settings), LocalEnvironment(cwd=str(tmp_path)),
                         tools=get_tools([{"type": "read_file"}]), system_template="system",
                         instance_template="{{task}}", cost_limit=0)
    assert agent.run("read file")["exit_status"] == "Answered" and len(calls) == 2
    assert "example" in calls[1][0]["input"][-1]["output"]
    assert calls[0][0]["tools"][0]["name"] == "read_file"


@pytest.mark.parametrize(("configs",), [([],), (["-c", "litecode.yaml", "-c", "chatgpt.yaml"],)])  # noqa: PT006
def test_chatgpt_startup_does_not_require_api_key_setup(tmp_path, configs):
    import subprocess
    import sys

    env = dict(os.environ, LITECODE_GLOBAL_CONFIG_DIR=str(tmp_path / "config"))
    env.pop("LITECODE_CONFIGURED", None)
    completed = subprocess.run([sys.executable, "-m", "litecode_agent", *configs, "--no-tui"],
                               input="/quit\n", text=True, capture_output=True, env=env, timeout=20)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert "Initial setup" not in completed.stdout and not (tmp_path / "config/auth").exists()
    assert "gpt-6-sol" in completed.stdout


def test_transient_failures_stop_at_configured_retry_limit(sdk_server):
    base, calls = sdk_server
    previous = os.environ.get("LITECODE_MODEL_RETRY_STOP_AFTER_ATTEMPT")
    os.environ["LITECODE_MODEL_RETRY_STOP_AFTER_ATTEMPT"] = "3"
    try:
        model = sdk_model(base, "retry-always")
        with pytest.raises(openai.RateLimitError):
            model.query([])
        assert len(calls) == len(model.request_events) == 3
        assert all(event["status"] == "failed" for event in model.request_events)
    finally:
        if previous is None:
            os.environ.pop("LITECODE_MODEL_RETRY_STOP_AFTER_ATTEMPT")
        else:
            os.environ["LITECODE_MODEL_RETRY_STOP_AFTER_ATTEMPT"] = previous


@pytest.mark.parametrize(("model_name", "failure"), [("empty-title", "FormatError"), ("incomplete-title", "OutputTruncated")])
def test_failed_session_naming_preserves_usage_and_continues_task(sdk_server, tmp_path, model_name, failure):
    base, calls = sdk_server
    agent = InteractiveAgent(sdk_model(base, model_name, model_kwargs={"stream": True}), LocalEnvironment(cwd=str(tmp_path)),
                             tools=ToolRegistry([]), system_template="system", instance_template="{{task}}",
                             cost_limit=0, generate_title=True, confirm_exit=False, output_path=tmp_path / "session.json")
    assert agent.run("hello")["exit_status"] == "Answered"
    assert agent.session_info["title"] == "hello" and agent.session_info["title_source"] == "task"
    assert agent.session_info["title_error"] == failure
    assert agent.n_calls == len(calls) == 2 and not agent.cost_complete
    assert agent.model.request_events[0]["validation"] == "rejected"
    assert agent.model.request_events[1]["validation"] == "accepted"
    assert litecode_usage(agent.serialize())["input_tokens"] == 60
    assert agent.session_info["title_response"]["usage"]["input_tokens"] == 30
    agent.generate_session_title("another task")
    assert len(calls) == 2


def test_done_items_without_terminal_event_are_not_executed(sdk_server):
    base, calls = sdk_server
    model = sdk_model(base, "compact-broken", model_kwargs={"stream": True})
    with pytest.raises(ResponseFailure, match="terminal"):
        model.query([])
    assert len(calls) == 1 and model.request_events[0]["status"] == "failed"


@pytest.mark.parametrize(("streaming", "name"), [(False, "failed-tool"), (True, "failed-tool"), (False, "filtered-tool"), (True, "filtered-tool")])
def test_unsuccessful_responses_do_not_return_executable_tools(sdk_server, streaming, name):
    base, calls = sdk_server
    model = sdk_model(base, name, model_kwargs={"stream": streaming})
    with pytest.raises((FormatError, ResponseFailure)):
        model.query([{"role": "user", "content": "read"}], tools=ToolRegistry([]))
    assert len(calls) == 1 and model.request_events[0]["usage"]["input_tokens"] == 30
    assert model.request_events[0].get("validation") != "accepted"


def test_restored_sdk_history_preserves_reasoning_and_tool_links(sdk_server, tmp_path):
    base, calls = sdk_server
    model = sdk_model(base, "compact-tool", model_kwargs={"stream": True, "store": False})
    first = model.query([{"role": "user", "content": "read"}], tools=ToolRegistry([]))
    history = [first, *model.format_observation_messages(first, [{"output": "contents", "returncode": 0, "exception_info": ""}])]
    path = tmp_path / "history.json"
    path.write_text(json.dumps(history))
    restored = json.loads(path.read_text())
    assert restored[0]["output"][0]["status"] is None
    assert restored[0]["output"][1]["status"] == "completed"
    final = model.query(restored, tools=ToolRegistry([]))
    assert final["extra"]["actions"] == []
    reasoning, call, observation = calls[-1][0]["input"]
    assert reasoning == {"type": "reasoning", "id": "rs_one", "summary": [], "encrypted_content": "encrypted-reasoning"}
    assert "status" not in call and "caller" not in call and "namespace" not in call
    assert call["call_id"] == observation["call_id"] == "call_one"
    assert history == restored
    assert restored[0]["output"][0]["status"] is None
    assert model.query([*restored, final, {"role": "user", "content": "continue"}], tools=ToolRegistry([]))["extra"]["actions"] == []
    assert calls[-1][0]["input"][-2]["status"] == "completed"
    assert calls[-1][0]["input"][-2]["phase"] == "final_answer"


def test_reported_model_identity_survives_restore_and_resets_on_switch(sdk_server):
    from litecode_agent.terminal.ui import model_label

    base, calls = sdk_server
    model = sdk_model(base, "alias")
    assert model_label(model) == "openai/alias"
    model.query([{"role": "user", "content": "hello"}], tools=ToolRegistry([]))
    assert model_label(model) == "openai/gpt-6-sol"
    assert model_label(model, resolved=False) == "openai/alias"
    assert calls[0][0]["model"] == "alias"
    assert model.request_events[0]["response_model"] == "gpt-6-sol"
    restored = sdk_model(base, "alias")
    restored.restore_runtime(model.serialize())
    assert model_label(restored) == "openai/gpt-6-sol"
    switched = sdk_model(base, "other")
    switched.restore_runtime(model.serialize())
    assert model_label(switched) == "openai/other"
    returned = sdk_model(base, "alias")
    returned.restore_runtime(switched.serialize())
    assert model_label(returned) == "openai/alias"


def test_sdk_wire_output_limit_fits_model_context(sdk_server, tmp_path):
    base, calls = sdk_server
    agent = DefaultAgent(sdk_model(base, "gpt-6-sol", context_window=8000, max_output_tokens=32768), LocalEnvironment(cwd=str(tmp_path)),
                         tools=ToolRegistry([]), system_template="system", instance_template="{{task}}", cost_limit=0,
                         memory={"enabled": True})
    assert agent.run("x" * 4000)["exit_status"] == "Answered"
    assert len(calls) == 1
    assert calls[0][0]["max_output_tokens"] + agent.last_request_tokens + 400 == 8000
    assert calls[0][0]["max_output_tokens"] < 32768


def test_old_session_recalculates_model_capacity_instead_of_cached_64k(sdk_server, tmp_path):
    from litecode_agent.agents import get_agent
    from litecode_agent.session import load_session

    base, calls = sdk_server
    agent = DefaultAgent(sdk_model(base, "gpt-6-sol", model_kwargs={"max_output_tokens": 32768}),
                         LocalEnvironment(cwd=str(tmp_path)), tools=ToolRegistry([]), system_template="system",
                         instance_template="{{task}}", cost_limit=0, memory={"enabled": True})
    assert agent.run("hello")["exit_status"] == "Answered"
    saved = agent.serialize()
    saved["info"]["config"]["model"]["max_output_tokens"] = None
    saved["context_budget"]["max_tokens"] = 64000
    saved["context_budget"]["input_budget"] = 59903
    path = tmp_path / "old.traj.json"
    path.write_text(json.dumps(saved))
    session = load_session(path)
    config = session.runtime_config()
    restored = get_agent(get_model(config=config["model"]), LocalEnvironment(cwd=str(tmp_path)), config["agent"], tools=ToolRegistry([]))
    restored.restore_session(session.data)
    assert restored.input_budget() == 922000 and restored.model.config.max_output_tokens == 32768
    assert restored.generation_options(1000) == {"max_output_tokens": 32768}
    assert len(calls) == 1
    config["agent"].setdefault("memory", {})["max_tokens"] = 64000
    limited = get_agent(get_model(config=config["model"]), LocalEnvironment(cwd=str(tmp_path)), config["agent"], tools=ToolRegistry([]))
    limited.restore_session(session.data)
    assert limited.budget_config().max_tokens == 1050000 and limited.input_budget() == 922000
    assert "max_tokens" not in limited.serialize()["info"]["config"]["agent"]["memory"]


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS Seatbelt backend")
@pytest.mark.parametrize(("workers", "quota"), [(1, 7), (3, 7)])
def test_read_only_exploration_shares_budget_without_history_or_tools(sdk_server, tmp_path, workers, quota):
    base, calls = sdk_server
    (tmp_path / "example.py").write_text("print(42)\n")
    parent = DefaultAgent(
        sdk_model(base, "tool"),
        SandboxEnvironment(cwd=str(tmp_path)),
        system_template="parent",
        instance_template="{{task}}",
        step_limit=quota,
        cost_limit=0,
        tools=get_tools([{"type": "explore_codebase", "max_workers": workers}]),
    )
    parent.messages = [{"role": "user", "content": "private parent history"}]
    call = ToolCall("batch", "explore_codebase", {"tasks": ["alpha", "beta", "gamma"]})
    result = parent.call_tool(call)
    assert result.success and len(calls) == parent.n_calls == 6
    assert len(parent.messages) == 1 and parent.model.request_events == []
    assert [item["status"] for item in json.loads(result.output)] == ["Answered"] * 3
    assert all({tool["name"] for tool in body["tools"]} == {"search_code", "read_file"} for body, _ in calls)
    assert "private parent history" not in json.dumps(calls)
    traces = [json.loads((parent.output_store.root / r["trace"]).read_text()) for r in result.metadata["children"]]
    assert [t["messages"][1]["extra"]["user_task"] for t in traces] == call.arguments["tasks"]
    assert all(t["info"]["config"]["environment"]["read_only"] for t in traces)
    assert not parent.call_tool(call).success and len(calls) == 6


@pytest.mark.asyncio
@pytest.mark.parametrize(("model_name", "hint"), [("failed", "usage limit"), ("context", "Context limit")])
async def test_fullscreen_request_failure_waits_for_explicit_retry(sdk_server, tmp_path, model_name, hint):
    from litecode_agent.session import load_session

    base, calls = sdk_server
    agent = InteractiveAgent(
        sdk_model(base, model_name, model_kwargs={"stream": True}),
        LocalEnvironment(cwd=str(tmp_path)),
        tools=ToolRegistry([]),
        system_template="system",
        instance_template="{{task}}",
        cost_limit=0,
        output_path=tmp_path / "recovery.json",
    )
    screen = ConversationScreen(lambda: agent.run("hello"), lambda: "offline")
    agent.ui.console = screen.output
    agent.ui.fullscreen = True
    async with screen.run_test(size=(100, 40)) as pilot:
        async def wait_for(kind):
            for _ in range(120):
                if screen.waiting and screen.input_kind == kind:
                    return
                await pilot.pause(0.025)
            pytest.fail(f"Expected {kind} prompt")

        try:
            await wait_for("recovery")
            assert load_session(agent.config.output_path).data["model_requests"][0]["status"] == "failed"
            assert agent.session_info["title_source"] == "task"
            for command in ("/usage", "/status", "/model test", "/retry"):
                assert len(calls) == 1
                screen.query_one(TaskInput).load_text(command)
                await pilot.pause()
                await pilot.press("enter")
                await wait_for("task" if command == "/retry" else "recovery")
            log = "\n".join(line.text for line in screen.query_one(RichLog).lines)
            assert "Request failed" in log and "Session usage" in log and "Session status" in log
            assert hint in log and "sdk-secret" not in log
            if model_name == "failed":
                assert "Cached input" in log and "Reasoning" in log
            assert len(calls) == 2 and calls[-1][0]["model"] == "test"
            assert load_session(agent.config.output_path).is_completed
        finally:
            screen.answers.put("/quit")
            await pilot.pause()
    screen.executor.shutdown()
    assert screen.result.result()["submission"] == "done"


@pytest.mark.asyncio
@pytest.mark.parametrize(("model_name",), [("preview",), ("explorer",)])  # noqa: PT006
async def test_live_preview_is_transient_and_explorers_finish_out_of_order(sdk_server, tmp_path, model_name):
    exploring = model_name == "explorer"
    if exploring and sys.platform != "darwin":
        pytest.skip("macOS Seatbelt backend")
    base, calls = sdk_server
    agent = InteractiveAgent(
        sdk_model(base, model_name, model_kwargs={"stream": True}),
        (SandboxEnvironment if exploring else LocalEnvironment)(cwd=str(tmp_path)),
        system_template="system",
        instance_template="{{task}}",
        cost_limit=0,
        output_path=tmp_path / "test.json",
        tools=get_tools([{"type": "explore_codebase"}]),
    )

    def execute():
        if exploring:
            result = agent.call_tool(ToolCall("batch", "explore_codebase", {"tasks": ["alpha", "beta"]}))
            assert result.success
            assert [r["trace"].split("/")[-1] for r in result.metadata["children"]] == ["0.traj.json", "1.traj.json"]
            return screen.request_input()
        return agent.run("test")

    screen = ConversationScreen(execute, lambda: "offline")
    screen.live_output = agent.live_output
    agent.ui.console = screen.output
    agent.ui.fullscreen = True
    async with screen.run_test(size=(48, 20)) as pilot:
        try:
            live = screen.query_one("#live", Static)
            for _ in range(120):
                if live.display and ("Answered" if exploring else "Live 中文") in live.content.plain:
                    break
                await pilot.pause(0.02)
            assert live.display
            if exploring:
                assert "1 · Running" in live.content.plain and "2 · Answered" in live.content.plain
            else:
                assert "Live 中文" in live.content.plain
            for _ in range(150):
                if screen.waiting:
                    break
                await pilot.pause(0.02)
            assert screen.waiting and not live.display and not agent.live_output()
            assert len(calls) == (2 if exploring else 1)
            assert "Live 中文" not in "".join(line.text for line in screen.query_one(RichLog).lines)
        finally:
            screen.answers.put("/quit")
            await pilot.pause()
    screen.executor.shutdown()
    screen.result.result()


def test_configured_prices_with_missing_usage_are_unknown():
    model = OpenAIResponseModel(model_name="offline", input_price_per_million=1, output_price_per_million=2)
    response = openai.types.responses.Response.model_construct(usage=None)
    cost = model._calculate_cost(response)
    assert model.cost_known and not cost["cost_known"] and cost["cost_usd"] is None
