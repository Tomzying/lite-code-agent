import copy

import litellm
import pytest

from litecode_agent.agents.default import DefaultAgent
from litecode_agent.environments.local import LocalEnvironment
from litecode_agent.memory import MemoryConfig, WorkingMemory
from litecode_agent.models.litellm_model import LitellmModel
from litecode_agent.models.test_models import DeterministicModel
from litecode_agent.tools import ToolRegistry


def make_agent(model, **memory):
    return DefaultAgent(
        model,
        LocalEnvironment(),
        system_template="system",
        instance_template="{{task}}",
        tools=ToolRegistry([]),
        memory={"enabled": True, **memory},
    )


@pytest.mark.parametrize("name", ["deepseek/deepseek-v4-pro", "deepseek/deepseek-flash"])
def test_model_capacity_drives_defaults_and_ignores_legacy_ceiling(name):
    agent = make_agent(LitellmModel(model_name=name, model_kwargs={"max_tokens": 32768}))
    config = agent.budget_config()
    assert config.max_tokens == 1_000_000
    assert config.reserve_output_tokens == 16384 and config.safety_margin_tokens == 4096
    assert config.keep_recent_tokens == 20000 and config.keep_recent_turns is None
    assert config.summary_max_chars is None and config.summary_input_max_tokens is None
    assert agent.compaction_threshold() == 979520
    assert agent.summary_output_limit() == 13107
    assert agent.input_budget(summary=True) == 982797
    assert agent.generation_options(10000) == {"max_tokens": 32768}
    assert agent.generation_options(983616) == {"max_tokens": 12288}
    assert agent.model.config.model_kwargs == {"max_tokens": 32768}

    limited = make_agent(agent.model, max_tokens=64000, summary_output_max_tokens=1200)
    assert limited.compaction_threshold() == 979520
    assert limited.input_budget(summary=True) == 994704 and limited.summary_output_limit() == 1200


def test_unknown_models_fall_back_and_switching_recalculates_defaults():
    agent = make_agent(LitellmModel(model_name="offline-unknown"))
    assert agent.budget_config().max_tokens == 64000 and agent.compaction_threshold() == 43520
    assert agent.generation_options(10000) == {"max_tokens": 16384}
    assert agent.serialize()["info"]["config"]["agent"]["memory"] == {"enabled": True}

    class SmallModel(DeterministicModel):
        def context_capacity(self):
            return 8000

    agent.model = SmallModel(outputs=[])
    config = agent.budget_config()
    assert config.max_tokens == 8000 and config.reserve_output_tokens == 800
    assert config.safety_margin_tokens == 400 and agent.summary_output_limit() == 640
    assert agent.compaction_threshold() == 6800 and agent.input_budget() == 6800


class FixedModel(LitellmModel):
    def __init__(self, text="done", **kwargs):
        super().__init__(model_name="deepseek/deepseek-v4-pro", **kwargs)
        self.requests = []
        self.text = text

    def _query(self, messages, **kwargs):
        self.requests.append((copy.deepcopy(messages), self.config.model_kwargs | kwargs))
        return litellm.ModelResponse(
            choices=[{"finish_reason": "stop", "message": {"role": "assistant", "content": self.text}}],
            usage={"prompt_tokens": 100, "completion_tokens": 20},
        )

    def _calculate_cost(self, response):
        return {"cost": 0.25}


@pytest.mark.parametrize("limit", [{}, {"max_tokens": 32768}, {"max_completion_tokens": 32768}])
def test_actual_main_request_uses_configured_or_default_limits(limit):
    model = FixedModel(model_kwargs=limit)
    agent = make_agent(model)
    assert agent.run("small task")["exit_status"] == "Answered"
    assert {key: model.requests[0][1][key] for key in limit} == limit
    assert ("max_tokens" in model.requests[0][1]) == (not limit or "max_tokens" in limit)
    assert ("max_completion_tokens" in model.requests[0][1]) == ("max_completion_tokens" in limit)
    assert agent.n_calls == 1 and agent.cost == 0.25


def test_main_request_cap_shrinks_to_remaining_space():
    model = FixedModel(context_window=8000, model_kwargs={"max_tokens": 32768})
    agent = make_agent(model)
    assert agent.run("x" * 8000)["exit_status"] == "Answered"
    cap = model.requests[0][1]["max_tokens"]
    assert 0 < cap < 32768 and cap + agent.last_request_tokens + 400 == 8000
    assert model.config.model_kwargs == {"max_tokens": 32768}


def test_large_summary_has_independent_cap_and_restores_without_truncation(tmp_path):
    from litecode_agent.session import load_session

    model = FixedModel(text="summary " * 4000, model_kwargs={"max_tokens": 32768})
    agent = make_agent(model)
    messages = [{"role": "assistant", "content": "previous work"}]
    result = agent.summarize_history("", messages)
    assert len(result["text"]) > 20000
    assert model.requests[0][1]["max_tokens"] == 13107 and model.requests[0][1]["tools"].names == []
    assert model.config.model_kwargs == {"max_tokens": 32768}
    assert agent.cost == 0.25 and agent.n_calls == 1 and agent.summary_requests[0]["usage"]
    agent.memory.update({"summary": result["text"]})
    agent.messages = [{"role": "system", "content": "system"}, {"role": "user", "content": "task"}, *messages]
    path = tmp_path / "summary.traj.json"
    agent.save(path)
    saved = load_session(path)
    assert saved.data["memory"]["summary"] == result["text"]
    restored = make_agent(model, **saved.runtime_config()["agent"]["memory"])
    assert restored.budget_config().max_tokens == 1_000_000
    assert saved.data["context_budget"]["compaction_threshold"] == 979520


def test_recent_history_has_no_default_eight_group_limit():
    memory = WorkingMemory(MemoryConfig(enabled=True, max_tokens=64000, compact_at=0.01))
    messages = [{"role": "system", "content": "system"}, {"role": "user", "content": "task"}]
    messages += [{"role": "assistant", "content": "work " * 200} for _ in range(10)]
    calls = []

    def summarize(previous, older):
        calls.append(older)
        return "short"

    context = memory.build_context(messages, {"role": "user", "content": memory.render()}, summarize)
    assert calls == [] and memory.summary_covered == 0 and context[3:] == messages[2:]


def test_explicit_summary_limits_remain_enforced():
    model = FixedModel(text="x" * 5000)
    agent = make_agent(model, summary_output_max_tokens=1200, summary_max_chars=4000)
    with pytest.raises(ValueError, match="oversized"):
        agent.summarize_history("", [{"role": "assistant", "content": "work"}])
    assert model.requests[0][1]["max_tokens"] == 1200
    assert agent.cost == 0.25 and agent.summary_requests[0]["status"] == "rejected"


def test_runtime_budget_reaches_model_without_accumulating_and_last_call_runs():
    import time

    model = FixedModel(model_kwargs={"timeout": 60})
    agent = make_agent(model)
    agent.config.step_limit = 2
    agent.config.wall_time_limit_seconds = 100
    agent._start_time = time.monotonic() - 80
    agent.add_messages({"role": "user", "content": "Implement the requested behavior"})
    agent.query()
    agent.query()
    assert agent.n_calls == 2 and len(model.requests) == 2
    for index, (messages, options) in enumerate(model.requests):
        assert len([m for m in messages if "<runtime_budget>" in str(m.get("content"))]) == 1
        assert f"remaining_calls: {2 - index}" in messages[-1]["content"]
        assert "Budget is nearly exhausted" in messages[-1]["content"]
        assert 0 < options["timeout"] <= 20 and "request_deadline" not in options
    assert not any("<runtime_budget>" in str(m.get("content")) for m in agent.messages)
    assert agent.messages[-1]["extra"]["runtime_budget"]["remaining_calls"] == 1
    assert model.config.model_kwargs == {"timeout": 60}


def test_expired_request_deadline_stops_before_provider_call():
    from litecode_agent.exceptions import TimeExceeded

    model = FixedModel()
    with pytest.raises(TimeExceeded):
        model.query([{"role": "user", "content": "task"}], **model.deadline_options(-1))
    assert model.requests == []
