import copy

from litecode_agent.agents.default import DefaultAgent
from litecode_agent.agents.execution_failures import ExecutionFailures, denoise_failures
from litecode_agent.config import get_config_from_spec
from litecode_agent.environments.local import LocalEnvironment
from litecode_agent.models.test_models import DeterministicModel, make_output
from litecode_agent.tools import ToolCall, ToolResult


def make_agent(tmp_path, outputs=(), **kwargs):
    return DefaultAgent(
        DeterministicModel(outputs=list(outputs)),
        LocalEnvironment(cwd=str(tmp_path)),
        system_template="system",
        instance_template="{{task}}",
        cost_limit=100,
        **kwargs,
    )


def test_repeated_dependency_failure_stops_after_observations(tmp_path):
    action = {
        "name": "bash",
        "arguments": {"command": "printf '%s\\n' \"ModuleNotFoundError: No module named 'missing'\"; exit 1"},
    }
    outputs = [make_output("inspect", [action]) for _ in range(7)]
    a = make_agent(tmp_path, outputs, memory={"enabled": True})
    status = a.run("fix dependency")
    assert status["exit_status"] == "ExecutionBlocked" and a.n_calls == 5
    assert status["blocker"]["count"] == 5 and len(a.memory.state.execution_blocks) == 1
    assert a.memory.state.failures == []
    observations = [m for m in a.messages if m.get("extra", {}).get("failure_event")]
    assert len(observations) == 5 and "execution_feedback" in observations[-1]["content"]
    context = denoise_failures(a.messages, a.execution_failures.records)
    assert len(context) == len(a.messages) and "Historical tool failure" in context[2 + 1]["content"]
    assert "execution_feedback" in context[-2]["content"]


def test_original_permission_diagnostic_survives_truncation_and_templates(tmp_path):
    a = make_agent(
        tmp_path,
        execution_feedback_templates={
            "permission_denied": "Evidence={{ evidence }}; count={{ count }}",
            "repeated_failure": "repeat={{ streak }}",
        },
    )
    raw = "setup\n" * 2000 + "Permission denied\n" + "cleanup\n" * 2000
    result = ToolResult(raw, False, returncode=1, raw_output=raw)
    category, evidence = a.execution_failures.classify("bash", result)
    assert category == "permission_denied" and evidence == "Permission denied"
    script = tmp_path / "fail.sh"
    script.write_text("#!/bin/sh\nprintf 'Permission denied\\n'; exit 1\n")
    call = ToolCall("1", "bash", {"command": "sh fail.sh"})
    first = a.call_tool(call)
    assert "Evidence=Permission denied" in first.output and "count=1" in first.output
    a.call_tool(call)
    third = a.call_tool(call)
    assert "repeat=3" in third.output
    assert a.config.model_dump()["execution_feedback_templates"]["permission_denied"].startswith("Evidence=")
    assert "permission_denied" in get_config_from_spec("litecode.yaml")["agent"]["execution_feedback_templates"]


def test_recovery_verification_resolves_only_matching_operation(tmp_path):
    tracker = ExecutionFailures()
    failure = ToolResult("ModuleNotFoundError: No module named 'x'", False, returncode=1)
    for _ in range(3):
        tracker.observe("run_test", {"path": "tests/a.py"}, failure, "tests/a.py")
    other = tracker.observe("run_test", {"path": "tests/b.py"}, failure, "tests/b.py")
    tracker.observe("apply_patch", {"patch": "change"}, ToolResult("applied", True), "apply_patch")
    assert all(r["status"] == "needs_verification" and r["streak"] == 0 for r in tracker.records.values())
    again = tracker.observe("run_test", {"path": "tests/a.py"}, failure, "tests/a.py")
    assert again["count"] == 4 and again["streak"] == 1
    tracker.observe("run_test", {"path": "tests/a.py"}, ToolResult("1 passed", True), "tests/a.py")
    assert tracker.records[again["id"]]["status"] == "resolved"
    assert tracker.records[other["id"]]["status"] == "needs_verification"


def test_test_failures_and_timeouts_do_not_trigger_blocker_termination(tmp_path):
    a = make_agent(tmp_path)
    for category, result in [
        ("test_failure", ToolResult("FAILED t::f - Permission denied", False, 1, metadata={"failed": 1})),
        ("timeout", ToolResult("", False, -1, metadata={"exception_type": "TimeoutExpired"})),
        ("unknown", ToolResult("something failed", False, 1)),
    ]:
        for _ in range(6):
            event = a.execution_failures.observe("run_test", {"path": category}, result, category)
            result.metadata["failure_event"] = event
            a.raise_for_protocol_errors([result])
        assert event["category"] == category


def test_denoising_preserves_pairs_and_resolved_status_without_mutation():
    tracker = ExecutionFailures()
    event = tracker.observe("bash", {"command": "bad"}, ToolResult("command not found", False, 127), "bad")
    messages = [
        {"role": "assistant", "tool_calls": [{"id": "1"}]},
        {
            "role": "tool",
            "tool_call_id": "1",
            "content": "long old error",
            "extra": {"failure_event": event, "output_id": "log1"},
        },
        {"role": "assistant", "tool_calls": [{"id": "2"}]},
        {"type": "function_call_output", "call_id": "2", "output": "latest error", "extra": {"failure_event": event}},
    ]
    original = copy.deepcopy(messages)
    context = denoise_failures(messages, tracker.records)
    assert messages == original and context[1]["tool_call_id"] == "1" and context[3]["output"] == "latest error"
    tracker.observe("bash", {"command": "bad"}, ToolResult("fixed", True), "bad")
    assert "status=resolved" in denoise_failures(messages, tracker.records)[3]["output"]
    restored = ExecutionFailures()
    restored.restore(tracker.snapshot())
    assert restored.snapshot() == tracker.snapshot()


def test_failed_session_restores_counts_and_external_recovery_can_continue(tmp_path):
    from litecode_agent.session import load_session

    (tmp_path / "fail.sh").write_text("#!/bin/sh\nprintf 'Permission denied\\n'; exit 1\n")
    action = {"name": "bash", "arguments": {"command": "sh fail.sh"}}
    a = make_agent(tmp_path, [make_output("retry", [action]) for _ in range(5)], memory={"enabled": True})
    assert a.run("fix permissions")["exit_status"] == "ExecutionBlocked"
    path = tmp_path / "blocked.traj.json"
    a.save(path)
    data = load_session(path).data
    assert list(data["execution_failures"]["records"].values())[0]["count"] == 5
    (tmp_path / "fail.sh").write_text("#!/bin/sh\nprintf 'fixed\\n'; exit 0\n")
    b = make_agent(tmp_path, [make_output("verify", [action]), make_output("done", [])], memory={"enabled": True})
    assert b.resume(data)["exit_status"] == "Answered"
    assert list(b.execution_failures.records.values())[0]["status"] == "resolved"
    assert b.memory.state.execution_blocks[0]["count"] == 5


def test_new_test_result_only_updates_exact_scope():
    from litecode_agent.memory import WorkingMemory

    memory = WorkingMemory()
    failure = ToolResult("failed", False, 1, metadata={"failed": 1})
    for path in ["tests/a.py", "tests/b.py"]:
        memory.observe_tool("run_test", {"path": path}, failure)
    memory.observe_tool("run_test", {"path": "tests/a.py"}, ToolResult("passed", True, metadata={"passed": 1}))
    assert memory.state.tests == ["tests/b.py: 1 failed", "tests/a.py: 1 passed"]
    assert memory.state.failures == ["Test failure: tests/b.py: 1 failed"]


def test_changing_unknown_or_timeout_output_is_new_evidence():
    tracker = ExecutionFailures()
    for raw in ["waiting on database", "database connected; still running tests"]:
        event = tracker.observe(
            "bash", {"command": "test"}, ToolResult(raw, False, -1, metadata={"timed_out": True}), "test"
        )
        assert event["count"] == 1
    assert len(tracker.records) == 2


def test_readonly_success_does_not_reset_blocker_and_bash_pytest_is_not_permission_block():
    tracker = ExecutionFailures()
    result = ToolResult("Permission denied", False, 1)
    first = tracker.observe("bash", {"command": "sh blocked.sh"}, result, "blocked")
    tracker.observe("bash", {"command": "ls"}, ToolResult("files", True), "ls")
    second = tracker.observe("bash", {"command": "sh blocked.sh"}, result, "blocked")
    assert second["id"] == first["id"] and second["streak"] == 2
    category, _ = tracker.classify("bash", ToolResult("FAILED tests/test_a.py::test_one - Permission denied", False, 1))
    assert category == "test_failure"


def test_long_failure_feedback_and_denoised_status_survive_memory_projection(tmp_path):
    a = make_agent(tmp_path, memory={"enabled": True})
    log = tmp_path / "log.txt"
    log.write_text("setup\n" * 2000 + "Permission denied\n" + "cleanup\n" * 2000)
    call = ToolCall("1", "bash", {"command": "cat log.txt; exit 1"})
    first = a.call_tool(call)
    assert "Permission denied" in first.output and first.metadata.get("output_id")
    second = a.call_tool(call)
    a.messages = [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "task"},
        {"role": "assistant", "tool_calls": [{"id": "1"}]},
        {
            "role": "tool",
            "tool_call_id": "1",
            "content": first.output,
            "extra": {**first.metadata, "raw_output": first.output},
        },
        {"role": "assistant", "tool_calls": [{"id": "2"}]},
        {
            "role": "tool",
            "tool_call_id": "2",
            "content": second.output,
            "extra": {**second.metadata, "raw_output": second.output},
        },
    ]
    projected = a.context_messages()
    assert "Historical tool failure" in projected[4]["content"]
    assert "Permission denied" in projected[4]["content"] and "occurrences=2" in projected[4]["content"]
    assert "cleanup" in a.messages[3]["content"]
