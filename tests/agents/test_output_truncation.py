import json

import litellm
import pytest

from litecode_agent.agents.default import DefaultAgent
from litecode_agent.environments.local import LocalEnvironment
from litecode_agent.models.litellm_model import LitellmModel
from litecode_agent.tools import ToolRegistry, get_tools


class FixedModel(LitellmModel):
    def __init__(self, responses, **kwargs):
        super().__init__(model_name="offline-test", context_window=16000, **kwargs)
        self.responses = iter(responses)
        self.requests = []

    def _query(self, messages, **kwargs):
        self.requests.append(self.config.model_kwargs | kwargs)
        response = next(self.responses)
        if isinstance(response, Exception):
            raise response
        return litellm.ModelResponse(**response)

    def _calculate_cost(self, response):
        return {"cost": 0.25}


def response(reason, arguments=None):
    message = {"role": "assistant", "content": "partial" if reason == "length" else "done"}
    if arguments is not None:
        message["tool_calls"] = [
            {"id": "c1", "type": "function", "function": {"name": "apply_patch", "arguments": arguments}}
        ]
    return {
        "choices": [{"finish_reason": reason, "message": message}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 20},
    }


def agent(model, **kwargs):
    return DefaultAgent(
        model,
        LocalEnvironment(),
        tools=ToolRegistry([]),
        system_template="sys",
        instance_template="{{task}}",
        memory={"enabled": True, "reserve_output_tokens": 4096, "safety_margin_tokens": 400},
        **kwargs,
    )


@pytest.mark.parametrize("limit", [{}, {"max_tokens": 6000}, {"max_completion_tokens": 7000}])
def test_generation_cap_reserves_input_headroom(limit):
    model = FixedModel([response("stop")], model_kwargs=limit)
    a = agent(model)
    a.run("task")
    sent = model.requests[0]
    assert {k: sent[k] for k in ("max_tokens", "max_completion_tokens", "max_output_tokens") if k in sent} == (limit or {"max_tokens": 4096})
    assert a.input_budget() == 16000 - 400 - 4096
    assert a.compaction_threshold() == a.input_budget()


def test_truncation_patch_error_truncation_preserves_records(tmp_path):
    model = FixedModel(
        [
            response("length", '{"patch":"complete but discarded"}'),
            response("tool_calls", '{"patch":"invalid"}'),
            response("length", '{"patch":'),
        ]
    )
    path = tmp_path / "run.json"
    a = agent(model, output_path=path)
    a.tools = get_tools()
    assert a.run("task")["exit_status"] == "OutputTruncated"
    assert a.n_consecutive_format_errors == 1 and a.n_calls == 3 and a.cost == 0.75
    data = json.loads(path.read_text())
    events = [m for m in data["messages"] if m.get("extra", {}).get("interrupt_type") == "OutputTruncated"]
    assert len(events) == 2
    assert all(
        m["extra"]["response"]["usage"]["completion_tokens"] == 20 and m["extra"]["cost"] == 0.25 for m in events
    )
    tool_results = [m for m in data["messages"] if m.get("role") == "tool"]
    assert len(tool_results) == 1 and tool_results[0]["extra"]["returncode"] != 0
    assert sum(bool(m.get("extra", {}).get("truncation_recovery")) for m in data["messages"]) == 1


def test_provider_context_rejection_is_saved(tmp_path):
    model = FixedModel(
        [
            litellm.exceptions.ContextWindowExceededError(
                message="context too long", model="offline-test", llm_provider="openai"
            )
        ]
    )
    path = tmp_path / "run.json"
    a = agent(model, output_path=path)
    assert a.run("task")["exit_status"] == "ContextBudgetExceeded"
    assert json.loads(path.read_text())["messages"][-1]["extra"]["source"] == "provider"
