from typing import Any

import pytest

from litecode_agent.agents.default import DefaultAgent
from litecode_agent.memory import MemoryConfig, WorkingMemory
from litecode_agent.models.test_models import DeterministicModel, make_output
from litecode_agent.tools import ToolArgumentError, ToolCall, ToolContext, ToolRegistry, ToolResult, get_tools
from litecode_agent.tools.update_memory import UpdateMemoryTool


class UnusedEnvironment:
    config = {}

    def execute(self, action: dict, cwd: str = "", *, timeout: int | None = None) -> dict[str, Any]:
        raise AssertionError("update_memory must not execute environment commands")

    def get_template_vars(self, **kwargs) -> dict[str, Any]:
        return kwargs

    def serialize(self) -> dict:
        return {}


def tool_message(call_id: str, content: str) -> dict:
    return {
        "role": "tool",
        "tool_call_id": call_id,
        "content": content,
        "extra": {"raw_output": content},
    }


def test_memory_updates_deduplicate_and_collect_tool_facts():
    memory = WorkingMemory()
    memory.reset("Fix totals")
    memory.update(
        {
            "plan": ["inspect", "test"],
            "add_findings": ["bug is in totals.py", "bug is in totals.py"],
            "next_step": "patch",
        }
    )
    memory.observe_tool(
        "apply_patch",
        {"patch": "diff"},
        ToolResult("ok", True, metadata={"changed_files": ["totals.py"]}),
    )
    memory.observe_tool(
        "run_test",
        {"runner": "pytest", "path": "tests/test_totals.py"},
        ToolResult("1 passed", True, metadata={"passed": 1}),
    )
    assert memory.state.model_dump() == {
        "goal": "Fix totals",
        "summary": "",
        "plan": ["inspect", "test"],
        "completed": [],
        "findings": ["bug is in totals.py"],
        "changes": ["Modified totals.py"],
        "tests": ["tests/test_totals.py: 1 passed"],
        "failures": [],
        "next_step": "patch",
        "execution_blocks": [],
    }


def test_context_compaction_preserves_full_history_and_tool_pairs():
    memory = WorkingMemory(
        MemoryConfig(enabled=True, max_tokens=4000, compact_at=0.2, keep_recent_turns=1, max_tool_output_chars=1000)
    )
    memory.reset("task")
    old_output = "old-result\n" * 250
    recent_output = "recent-result\n" * 250
    messages = [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "task"},
        {"role": "assistant", "content": "old", "tool_calls": [{"id": "old"}]},
        tool_message("old", old_output),
        {"role": "assistant", "content": "recent", "tool_calls": [{"id": "recent"}]},
        tool_message("recent", recent_output),
    ]
    context = memory.build_context(
        messages, {"role": "user", "content": memory.render()}, lambda old, new: "old result"
    )
    assert len(messages) == 6 and messages[-1]["content"] == recent_output
    assert [message.get("tool_call_id") for message in context if message.get("role") == "tool"] == ["recent"]
    assert "<memory>" in context[2]["content"] and context[-1]["content"] == recent_output
    assert memory.compactions == 1 and memory.omitted_messages == 2
    assert memory.state.summary == "old result" and memory.summary_covered == 2


@pytest.mark.parametrize(("covered", "accepted"), [(2, False), (3, True), (4, True)])
def test_partial_summary_must_end_after_all_tool_results(covered, accepted):
    memory = WorkingMemory(MemoryConfig(enabled=True, keep_recent_turns=1))
    messages = [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "task"},
        {"role": "assistant", "tool_calls": [{"id": "a"}, {"id": "b"}]},
        tool_message("a", "first"),
        tool_message("b", "second"),
        {"role": "assistant", "content": "next"},
        {"role": "assistant", "content": "recent"},
    ]
    context = memory.build_context(
        messages,
        {"role": "user"},
        lambda previous, pending: {"text": "summary", "covered": covered},
        compact_threshold=1,
    )
    assert memory.summary_covered == (covered if accepted else 0)
    assert context[3:] == messages[2 + memory.summary_covered :]


def test_disabled_memory_does_not_change_model_context():
    memory = WorkingMemory()
    messages = [{"role": "system", "content": "system"}, {"role": "user", "content": "task"}]
    assert memory.build_context(messages, {"role": "user", "content": memory.render()}) == messages


def test_compaction_failure_keeps_all_messages():
    memory = WorkingMemory(MemoryConfig(enabled=True, max_tokens=4000, compact_at=0.1, keep_recent_turns=1))
    messages = [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "task"},
        {"role": "assistant", "content": "important cause: division by zero" * 40},
        {"role": "assistant", "content": "recent work" * 40},
    ]

    def failed_summary(previous: str, older: list[dict]) -> str:
        raise ValueError("model unavailable")

    assert memory.build_context(messages, {"role": "user", "content": memory.render()}, failed_summary) == [
        *messages[:2],
        {"role": "user", "content": memory.render()},
        *messages[2:],
    ]
    assert memory.summary_covered == 0 and memory.compactions == 0


def test_compaction_reuses_summary_until_new_messages_are_omitted():
    memory = WorkingMemory(MemoryConfig(enabled=True, max_tokens=4000, compact_at=0.1, keep_recent_turns=1))
    messages = [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "task"},
        {"role": "assistant", "content": "cause: division by zero" * 100},
        {"role": "assistant", "content": "recent" * 100},
    ]

    def summary(previous: str, older: list[dict]) -> str:
        assert not previous and len(older) == 1
        return "The cause was division by zero."

    first = memory.build_context(messages, {"role": "user", "content": memory.render()}, summary)
    second = memory.build_context(messages, {"role": "user", "content": memory.render()}, summary)
    assert first == second and "division by zero" in second[2]["content"]
    assert memory.compactions == 1 and memory.summary_covered == 1


def test_agent_uses_model_to_summarize_and_tracks_cost():
    agent = DefaultAgent(
        DeterministicModel(outputs=[make_output("Cause: division by zero; next: run tests.", [])], context_window=8000),
        UnusedEnvironment(),
        system_template="system",
        instance_template="task",
        memory={"enabled": True, "compact_at": 0.1, "keep_recent_turns": 1},
    )
    agent.memory.reset("Fix division by zero")
    agent.messages = [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "task"},
        {"role": "assistant", "content": "Found division by zero" * 100},
        {"role": "assistant", "content": "Recent work" * 100},
    ]
    context = agent.context_messages()
    assert "Cause: division by zero" in context[2]["content"]
    assert agent.n_calls == 1 and agent.cost == 1.0
    assert agent.memory.summary_covered == 1 and len(context) == 4


def test_update_memory_tool_changes_state_without_using_environment():
    memory = WorkingMemory()
    result = ToolRegistry([UpdateMemoryTool()]).execute(
        ToolCall(
            "memory-1",
            "update_memory",
            {"add_completed": ["located bug"], "add_findings": ["line 42"], "next_step": "patch"},
        ),
        ToolContext(UnusedEnvironment(), memory=memory),
    )
    assert result.success and result.metadata == {"memory_updated": True}
    assert memory.state.completed == ["located bug"] and memory.state.next_step == "patch"
    with pytest.raises(ToolArgumentError, match="at most 500 characters"):
        ToolRegistry([UpdateMemoryTool()]).execute(
            ToolCall("memory-2", "update_memory", {"add_findings": ["x" * 501]}),
            ToolContext(UnusedEnvironment(), memory=memory),
        )


def test_memory_serialization_contains_context_statistics():
    memory = WorkingMemory()
    memory.reset("persist me")
    data = memory.serialize()
    assert data["memory"]["goal"] == "persist me"
    assert data["context_stats"] == {
        "estimated_tokens": 0,
        "compactions": 0,
        "omitted_messages": 0,
        "summary_covered": 0,
        "failed_compaction": "",
        "compaction_events": [],
        "estimate_approximate": True,
    }


@pytest.mark.parametrize(("tool", "enabled"), [("read_output", True), ("bash", False)])
def test_agent_prunes_old_output_only_when_read_output_is_available(tool, enabled):
    agent = DefaultAgent(
        DeterministicModel(outputs=[]),
        UnusedEnvironment(),
        system_template="sys",
        instance_template="task",
        memory={"enabled": True},
        tools=get_tools([{"type": tool}]),
    )
    old = tool_message("old", "useful tail")
    old["extra"]["output_id"] = output_id = agent.output_store.save("useful tail")
    agent.messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "task"},
        {"role": "assistant", "content": "old"},
        old,
        {"role": "assistant", "content": "new"},
    ]
    content = agent.context_messages()[4]["content"]
    if enabled:
        assert "read_output" in content and output_id in content
        agent.output_store.path(output_id).unlink()
        assert agent.context_messages()[4]["content"] == "useful tail"
    else:
        assert content == "useful tail"
    assert old["content"] == "useful tail"
