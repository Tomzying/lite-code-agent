import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread

import litellm
import pytest
import yaml
from typer.testing import CliRunner

from litecode_agent.models.catalog import available_models
from litecode_agent.models.litellm_model import LitellmModel
from litecode_agent.models.litellm_response_model import LitellmResponseModel


@pytest.mark.skipif(
    not Path("downloads/explicit-edit-benchmark").is_dir(), reason="Requires pinned Explicit Edit source"
)
def test_pilot_stops_queued_trials_on_real_authentication_failure(model_server, tmp_path):
    from litecode_agent.run.benchmarks.explicit_edit import app

    base, calls = model_server
    profile = tmp_path / "model.yaml"
    profile.write_text(
        yaml.safe_dump(
            {
                "model": {
                    "model_name": "openai/gpt-4.1",
                    "model_class": "litellm",
                    "api_key_env": "LITELLM_TEST_CATALOG_KEY",
                    "model_kwargs": {"api_base": base + "/bad"},
                }
            }
        )
    )
    output = tmp_path / "pilot"
    result = CliRunner().invoke(
        app,
        [
            "--model-config",
            str(profile),
            "--output",
            str(output),
            "--workers",
            "1",
            "--timeout",
            "10",
            "--infra-failure-limit",
            "1",
        ],
    )
    assert result.exit_code == 0, result.output
    interruption = json.loads((output / "interruption.json").read_text())
    assert not interruption["valid_as_complete_run"] and interruption["cancelled_trials"] >= 46
    results = list(output.glob("*/*/result.json"))
    assert 1 <= len(results) <= 2 and all(not json.loads(p.read_text())["grade"]["passed"] for p in results)
    events = [event for path in results
              for event in json.loads(path.with_name("agent.traj.json").read_text())["model_requests"]]
    assert len(events) == len(calls) == 1
    assert events[0]["status"] == "failed" and events[0]["http_status"] == 401


@pytest.fixture
def model_server():
    calls = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))))
            calls.append((self.path, self.headers.get("Authorization")))
            failed = self.path.startswith("/bad")
            self.send_response(401 if failed else 200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            if failed:
                payload = {"error": {"message": "Denied", "type": "authentication_error", "code": "invalid_api_key"}}
            elif self.path.endswith("/responses"):
                payload = {
                    "object": "response",
                    "id": "resp_test",
                    "created_at": 1,
                    "status": "completed",
                    "model": body["model"],
                    "output": [
                        {
                            "type": "message",
                            "id": "msg_test",
                            "status": "completed",
                            "role": "assistant",
                            "content": [{"type": "output_text", "text": "done", "annotations": []}],
                        }
                    ],
                    "usage": {"input_tokens": 50, "output_tokens": 10, "total_tokens": 60},
                }
            else:
                payload = {
                    "object": "chat.completion",
                    "id": "chat_test",
                    "created": 1,
                    "model": body["model"],
                    "choices": [
                        {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "done"}}
                    ],
                    "usage": {"prompt_tokens": 50, "completion_tokens": 10, "total_tokens": 60},
                }
            self.wfile.write(json.dumps(payload).encode())

        def do_GET(self):
            calls.append((self.path, self.headers.get("Authorization")))
            self.send_response(503 if self.path.startswith("/bad") else 200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"data": [{"id": "gpt-test"}, {"id": "other-model"}]}).encode())

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    os.environ["LITELLM_TEST_CATALOG_KEY"] = "test-credential"
    try:
        yield f"http://127.0.0.1:{server.server_port}", calls
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
        del os.environ["LITELLM_TEST_CATALOG_KEY"]


@pytest.mark.parametrize(("model_class",), [(LitellmModel,), (LitellmResponseModel,)])  # noqa: PT006
def test_real_requests_record_success_and_failure_without_secret_values(model_server, model_class):
    base, _ = model_server
    model = model_class(
        model_name="openai/gpt-4.1", api_key_env="LITELLM_TEST_CATALOG_KEY", model_kwargs={"api_base": base}
    )
    assert model.query([{"role": "user", "content": "hello"}])["extra"]["cost"] > 0
    event = model.serialize()["model_requests"][0]
    assert event["status"] == "completed" and event["query"] == event["attempt"] == 1 and event["seconds"] >= 0
    model.config.model_kwargs["api_base"] = base + "/bad"
    with pytest.raises(litellm.AuthenticationError):
        model.query([{"role": "user", "content": "hello"}])
    assert model.request_events[-1]["status"] == "failed" and model.request_events[-1]["http_status"] == 401
    assert "test-credential" not in json.dumps(model.serialize())


def test_catalog_discovers_routes_credentials_and_isolates_failed_services(model_server):
    base, calls = model_server
    catalog = {
        "provider": "openai",
        "api_base": base + "/codex/v1",
        "api_key_env": "LITELLM_TEST_CATALOG_KEY",
        "model_class": "litellm_response",
    }
    profiles, warnings = available_models(
        {"model_name": "offline/current"},
        {"custom": {"model_name": "offline/custom"}},
        {"proxy": catalog, "failed": catalog | {"api_base": base + "/bad"}},
    )
    assert set(profiles) == {"offline/current", "custom", "proxy/gpt-test", "proxy/other-model"}
    assert profiles["proxy/gpt-test"]["model_kwargs"]["api_base"] == base + "/codex/v1"
    assert profiles["proxy/gpt-test"]["model_class"] == "litellm_response"
    assert warnings == ["failed: model list unavailable (HTTPError)"]
    assert ("/codex/v1/models", "Bearer test-credential") in calls
    candidate = LitellmResponseModel(**{k: v for k, v in profiles["proxy/gpt-test"].items() if k != "model_class"})
    assert candidate.credential_options() == {"api_key": "test-credential"}
    assert "test-credential" not in json.dumps(candidate.config.model_dump())


def test_switch_preparation_preserves_tool_pairs_and_original_history():
    chat = [
        {"role": "user", "content": "edit"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": "call-1", "type": "function", "function": {"name": "read_file", "arguments": '{"path":"a"}'}}
            ],
        },
        {"role": "tool", "tool_call_id": "call-1", "content": "file contents", "extra": {"private": True}},
    ]
    before = json.dumps(chat)
    response = LitellmResponseModel(model_name="openai/gpt-test")._prepare_messages_for_api(chat)
    assert response[1]["type"] == "function_call" and response[2]["call_id"] == "call-1"
    assert response[2]["output"] == "file contents" and json.dumps(chat) == before
    messages = [
        chat[0],
        {"object": "response", "output": [{"type": "reasoning", "encrypted_content": "not-portable"}, response[1]]},
        response[2],
    ]
    restored = LitellmModel(model_name="dashscope/qwen-test")._prepare_messages_for_api(messages)
    assert restored == [
        {"role": "user", "content": "edit"},
        chat[1],
        {"role": "tool", "tool_call_id": "call-1", "content": "file contents"},
    ]


def test_unknown_pricing_does_not_become_zero_cost(model_server, tmp_path):
    from litecode_agent.agents.default import DefaultAgent
    from litecode_agent.environments.local import LocalEnvironment
    from litecode_agent.run.benchmarks.harness_worker import litecode_usage
    from litecode_agent.tools import ToolRegistry

    base, calls = model_server
    agent = DefaultAgent(LitellmModel(model_name="openai/litecode-unpriced-model", cost_tracking="ignore_errors",
                                     api_key_env="LITELLM_TEST_CATALOG_KEY", model_kwargs={"api_base": base}),
                         LocalEnvironment(cwd=str(tmp_path)), tools=ToolRegistry([]),
                         system_template="system", instance_template="{{task}}", cost_limit=0)
    assert agent.run("hello")["exit_status"] == "Answered"
    assert len(calls) == 1 and not agent.cost_complete
    assert agent.model.request_events[0]["cost_usd"] is None
    assert litecode_usage(agent.serialize())["cost_usd"] is None


def test_text_adapter_uses_shared_credentials_and_request_ledger(model_server):
    from litecode_agent.models.litellm_textbased_model import LitellmTextbasedModel

    base, calls = model_server
    model = LitellmTextbasedModel(model_name="openai/gpt-4.1", auth={"type": "api_key", "api_key_env": "LITELLM_TEST_CATALOG_KEY"},
                                 model_kwargs={"api_base": base})
    assert model.query_summary([{"role": "user", "content": "summarize"}])["content"] == "done"
    assert calls == [("/chat/completions", "Bearer test-credential")]
    assert model.request_events[0]["purpose"] == "summary" and model.request_events[0]["usage"]["input_tokens"] == 50
