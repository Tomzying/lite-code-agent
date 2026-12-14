import copy

import pytest
from pydantic import ValidationError

from litecode_agent.agents.default import DefaultAgent
from litecode_agent.environments.local import LocalEnvironment
from litecode_agent.exceptions import ContextBudgetExceeded, LimitsExceeded
from litecode_agent.memory import MemoryConfig, WorkingMemory
from litecode_agent.models.litellm_model import LitellmModel
from litecode_agent.models.litellm_response_model import LitellmResponseModel
from litecode_agent.models.litellm_textbased_model import LitellmTextbasedModel
from litecode_agent.models.openrouter_model import OpenRouterModel
from litecode_agent.models.openrouter_response_model import OpenRouterResponseModel
from litecode_agent.models.openrouter_textbased_model import OpenRouterTextbasedModel
from litecode_agent.models.test_models import DeterministicModel, make_output
from litecode_agent.tools import ToolRegistry, get_tools


def make_agent(outputs=(), **kwargs):
    return DefaultAgent(
        DeterministicModel(outputs=list(outputs), context_window=8000),
        LocalEnvironment(),
        system_template="system",
        instance_template="{{task}}",
        tools=ToolRegistry([]),
        memory={"enabled": True, "compact_at": 0.1, "keep_recent_turns": 1},
        **kwargs,
    )


def test_config_defaults_and_invalid_reservations():
    small = MemoryConfig(max_tokens=1000)
    assert small.reserve_output_tokens == 100 and small.safety_margin_tokens == 50
    with pytest.raises(ValidationError):
        MemoryConfig(max_tokens=1000, reserve_output_tokens=950, safety_margin_tokens=100)
    assert MemoryConfig().summary_output_max_tokens == 13107


@pytest.mark.parametrize(
    "model_class",
    [
        LitellmModel,
        LitellmResponseModel,
        LitellmTextbasedModel,
        OpenRouterModel,
        OpenRouterResponseModel,
        OpenRouterTextbasedModel,
    ],
)
def test_actual_adapter_estimates_and_caps(model_class):
    model = model_class(model_name="offline-budget-model")
    messages = [{"role": "user", "content": "中文🙂", "extra": {"response": "x" * 100000}}]
    plain = [{"role": "user", "content": "中文🙂"}]
    assert model.request_budget(messages, []) == model.request_budget(plain, [])
    before = copy.deepcopy(messages)
    with_tools = model.request_budget(messages, get_tools())
    assert with_tools["tokens"] >= model.request_budget(plain, [])["tokens"] and messages == before
    if model.budget_style == "text":
        assert with_tools == model.request_budget(plain, [])
    elif model.budget_style == "responses":
        assert model.output_limit_options(120) == {"max_output_tokens": 120}
    else:
        assert model.output_limit_options(120) == {"max_tokens": 120}


def test_oversized_protected_user_request_is_not_sent():
    a = make_agent()
    assert a.run("Important user constraints " * 2000)["exit_status"] == "ContextBudgetExceeded"
    assert a.n_calls == 0 and "Important user constraints" in a.messages[1]["content"]


def test_rejected_checkpoint_keeps_history_and_suppresses_repetition():
    memory = WorkingMemory(MemoryConfig(enabled=True, max_tokens=1000, compact_at=0.1, keep_recent_turns=1))
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "task"},
        {"role": "assistant", "content": "older " * 400},
        {"role": "assistant", "content": "recent " * 600},
    ]
    calls = []

    def summarize(previous, history):
        calls.append(history)
        return "short"

    for _ in range(2):
        with pytest.raises(ContextBudgetExceeded):
            memory.build_context(messages, {"role": "user", "content": memory.render()}, summarize)
    assert len(calls) == 1 and memory.summary_covered == 0 and memory.state.summary == ""
    assert memory.serialize()["context_stats"]["failed_compaction"]


def test_summary_limit_prevents_main_call_and_accounts_cost():
    a = make_agent([make_output("valid summary", [])], step_limit=1)
    a.messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "task"},
        {"role": "assistant", "content": "older " * 350},
        {"role": "assistant", "content": "recent " * 150},
    ]
    with pytest.raises(LimitsExceeded):
        a.query()
    assert a.n_calls == 1 and a.cost == 1 and a.memory.summary_covered == 1
    assert a.summary_requests[0]["output_limit"] == 640


def test_incomplete_summary_and_bounded_prefix():
    output = make_output("partial", [])
    output["extra"]["response"] = {"choices": [{"finish_reason": "length"}], "usage": {"prompt_tokens": 123}}
    a = make_agent([output])
    a.messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "task"},
        {"role": "assistant", "content": "older " * 350},
        {"role": "assistant", "content": "recent " * 150},
    ]
    a.context_messages()
    assert a.memory.summary_covered == 0 and a.cost == 1
    assert a.summary_requests[0]["status"] == "rejected"
    assert a.summary_requests[0]["usage"]["prompt_tokens"] == 123
    b = make_agent([make_output("short", [])])
    b.config.memory.summary_input_max_tokens = 1800
    result = b.summarize_history(
        "", [{"role": "assistant", "content": "first " * 100}, {"role": "assistant", "content": "second " * 600}]
    )
    assert result["covered"] == 1 and result["input_tokens"] <= 1800


def test_pruning_recoverable_logs_preserves_latest_group_and_user_constraints():
    memory = WorkingMemory(MemoryConfig(enabled=True, max_tokens=8000))
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "task"},
        {"role": "assistant", "tool_calls": [{"id": "old"}]},
        {
            "role": "tool",
            "tool_call_id": "old",
            "content": "noise " * 10000,
            "extra": {"raw_output": "noise", "output_id": "log-1", "returncode": 1},
        },
        {"role": "user", "content": "Do not modify tests"},
        {"role": "assistant", "tool_calls": [{"id": "new"}]},
        {"role": "tool", "tool_call_id": "new", "content": "active failure"},
    ]
    before = copy.deepcopy(messages)
    context = memory.build_context(messages, {"role": "user", "content": memory.render()}, can_read_output=True)
    assert messages == before and "log-1" in context[4]["content"]
    assert context[-1]["content"] == "active failure" and any(
        m.get("content") == "Do not modify tests" for m in context
    )


def test_generation_caps_use_remaining_context():
    a = make_agent()
    a.model = OpenRouterModel(model_name="offline-budget-model", context_window=8000, model_kwargs={"max_tokens": 4000})
    assert a.input_budget() == 6800
    assert a.generation_options(5500) == {"max_tokens": 2100}
    assert a.model.config.model_kwargs == {"max_tokens": 4000}
    assert a.input_budget(summary=True) == 6960
    a.model = OpenRouterResponseModel(model_name="offline-budget-model", context_window=8000, model_kwargs={"max_output_tokens": 5000})
    assert a.input_budget() == 6800
    assert a.generation_options(5500) == {"max_output_tokens": 2100}
    assert a.model.output_limit_options(120) == {"max_output_tokens": 120}


def test_budget_exit_and_failed_checkpoint_restore(tmp_path):
    from litecode_agent.session import load_session

    a = make_agent()
    a.messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "task"},
        {"role": "assistant", "content": "old " * 400},
        {"role": "assistant", "content": "active " * 3000},
    ]
    for _ in range(2):
        with pytest.raises(ContextBudgetExceeded):
            a.context_messages()
    assert a.n_calls == 1
    path = tmp_path / "budget.traj.json"
    a.save(path)
    data = load_session(path).data
    assert data["context_stats"]["failed_compaction"]
    assert len(data["summary_requests"]) == 1
    b = make_agent()
    status = b.resume(data)
    assert status["exit_status"] == "ContextBudgetExceeded" and b.n_calls == 1
    assert b.memory.summary_covered == 0 and b.memory.failed_compaction == a.memory.failed_compaction


def test_empty_and_tool_summaries_preserve_checkpoint():
    for response in [make_output("", []), make_output("summary", [{"name": "bash", "arguments": {"command": "true"}}])]:
        a = make_agent([response])
        a.memory.state.summary = "previous checkpoint"
        with pytest.raises(ValueError):
            a.summarize_history("previous checkpoint", [{"role": "assistant", "content": "older"}])
        assert a.memory.state.summary == "previous checkpoint" and a.memory.summary_covered == 0
        assert a.cost == 1 and a.summary_requests[-1]["status"] == "rejected"
