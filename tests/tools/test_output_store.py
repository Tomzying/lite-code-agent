import json
import shlex
from pathlib import Path

import pytest

from litecode_agent.agents.default import DefaultAgent
from litecode_agent.environments.local import LocalEnvironment
from litecode_agent.models.test_models import DeterministicModel
from litecode_agent.tools import ToolCall, ToolContext, ToolError, ToolResult
from litecode_agent.tools.output_store import OutputStore
from litecode_agent.tools.read_output import ReadOutputArguments, ReadOutputTool
from litecode_agent.tools.run_test import RunTestArguments, RunTestTool


def agent(tmp_path: Path) -> DefaultAgent:
    return DefaultAgent(
        DeterministicModel(outputs=[]),
        LocalEnvironment(cwd=str(tmp_path)),
        system_template="system",
        instance_template="task",
    )


def test_agent_preserves_middle_output_and_exports_logs(tmp_path):
    a = agent(tmp_path)
    raw = "begin\n" * 2000 + "MIDDLE EVIDENCE\n" + "end\n" * 2000
    result = a.call_tool(ToolCall("1", "bash", {"command": f"printf %s {shlex.quote(raw)}"}))
    assert len(result.output) <= 8000 and "read_output" in result.output
    output_id = result.metadata["output_id"]
    assert a.output_store.path(output_id).read_text() == raw and result.raw_output is None
    page = a.call_tool(ToolCall("2", "read_output", {"output_id": output_id, "start_line": 2001, "max_lines": 1}))
    assert "MIDDLE EVIDENCE" in page.output and page.metadata["next_line"] == 2002
    path = tmp_path / "run.traj.json"
    saved = a.save(path)
    restored = OutputStore(json.loads(path.read_text())["output_store"]["root"])
    assert restored.path(output_id).read_text() == raw
    assert raw not in json.dumps(saved) and restored.root == path.with_suffix(".outputs")


def test_unicode_long_line_can_be_read_without_losing_characters(tmp_path):
    store = OutputStore(tmp_path / "logs")
    raw = "汉字🙂" * 6000 + "\nlast\n"
    output_id = store.save(raw)
    context = ToolContext(LocalEnvironment(), output_store=store)
    line, offset, pieces = 1, 0, []
    while line:
        result = ReadOutputTool().run(ReadOutputArguments(output_id=output_id, start_line=line, offset=offset), context)
        assert len(result.output) < 8000
        pieces.append(result.output.split("\n", 1)[1])
        line, offset = result.metadata["next_line"], result.metadata["next_offset"]
    assert "".join(pieces) == raw
    with pytest.raises(ToolError):
        store.path("../secret")
    store.path(output_id).unlink()
    with pytest.raises(ToolError, match="missing"):
        store.path(output_id)


def test_output_save_failure_is_reported(tmp_path):
    a = agent(tmp_path)
    blocked = tmp_path / "not_a_directory"
    blocked.write_text("occupied")
    a.output_store = OutputStore(blocked)
    result = a.prepare_tool_output("bash", ToolResult("x" * 20000, True))
    assert "could not be saved" in result.output and "output_id" not in result.metadata
    assert "output_save_error" in result.metadata and len(result.output) <= 8000


def test_pytest_evidence_and_counts_are_extracted_before_truncation(tmp_path):
    # Execute an actual local command that prints a pytest-shaped long log.
    raw = (
        "setup\n" * 3000
        + "E   AssertionError: middle evidence\nFAILED tests/test_demo.py::test_bug\n1 failed, 3 passed\n"
        + "cleanup\n" * 3000
    )
    script = tmp_path / "python"
    script.write_text("#!/bin/sh\nprintf %s " + shlex.quote(raw) + "\nexit 1\n")
    script.chmod(0o755)
    context = ToolContext(LocalEnvironment(cwd=str(tmp_path), env={"PATH": str(tmp_path) + ":/usr/bin:/bin"}))
    result = RunTestTool(max_chars=2000).run(RunTestArguments(runner="pytest"), context)
    assert not result.success and result.metadata["failed"] == 1 and result.metadata["passed"] == 3
    assert "middle evidence" in result.output and "test_bug" in result.output
    assert result.raw_output == raw


def test_last_page_is_not_skipped_and_log_survives_session_resume(tmp_path):
    import shutil

    from litecode_agent.models.test_models import make_output
    from litecode_agent.session import load_session

    a = agent(tmp_path)
    a.messages = [{"role": "system", "content": "system"}, {"role": "user", "content": "task"}]
    output_id = a.output_store.save("first\nlast\n")
    original = tmp_path / "original" / "run.traj.json"
    a.save(original)
    moved = tmp_path / "moved"
    shutil.move(str(original.parent), moved)
    session = load_session(moved / "run.traj.json")
    b = DefaultAgent(
        DeterministicModel(outputs=[make_output("done", [])]),
        LocalEnvironment(),
        system_template="system",
        instance_template="task",
    )
    b.resume(session.data)
    first = b.call_tool(ToolCall("1", "read_output", {"output_id": output_id, "max_lines": 1}))
    assert first.metadata["next_line"] == 2
    last = b.call_tool(ToolCall("2", "read_output", {"output_id": output_id, "start_line": 2, "max_lines": 1}))
    assert "last" in last.output and last.metadata["next_line"] == 0


def test_timeout_keeps_partial_log_and_exit_status(tmp_path):
    a = agent(tmp_path)
    result = a.call_tool(
        ToolCall("1", "bash", {"command": "python -u -c 'import time; print(\"x\" * 20000); time.sleep(3)'"})
    )
    # This command completes normally; test timeout through the configurable tool.
    from litecode_agent.tools import ToolRegistry
    from litecode_agent.tools.bash import BashTool

    a.tools = ToolRegistry([BashTool(timeout=1)])
    result = a.call_tool(
        ToolCall("2", "bash", {"command": "python -u -c 'import time; print(\"x\" * 20000); time.sleep(3)'"})
    )
    assert not result.success and result.returncode == -1
    assert result.metadata["exception_type"] == "TimeoutExpired"
    assert "x" * 20000 in a.output_store.path(result.metadata["output_id"]).read_text()


def test_search_limit_distinguishes_unavailable_matches_from_saved_text(tmp_path):
    a = agent(tmp_path)
    (tmp_path / "sample.py").write_text("needle\n" * 40)
    result = a.call_tool(ToolCall("a", "search_code", {"query": "needle", "path": "sample.py", "max_results": 2}))
    assert result.metadata["matches"] == 40 and result.metadata["result_limit_reached"]
    assert "output_id" not in result.metadata and "narrow" in result.output.lower()
    (tmp_path / "sample.py").write_text(("needle" + "a" * 12000 + "\n") * 3)
    result = a.call_tool(ToolCall("b", "search_code", {"query": "needle", "path": "sample.py", "max_results": 2}))
    saved = a.output_store.path(result.metadata["output_id"]).read_text()
    assert saved.count("needle") == 2 and "__LITECODE_MATCH_COUNT__" not in saved and "narrow" in result.output.lower()


def test_memory_tracks_edits_and_skips_cancelled_tests(tmp_path):
    a = agent(tmp_path)
    for name, args in [
        ("write_file", {"content": "one"}),
        ("edit_file", {"edits": [{"old_text": "one", "new_text": "two"}]}),
    ]:
        a.memory.reset()
        assert a.call_tool(ToolCall("a", name, {"path": "demo.py", **args})).success
        assert a.memory.state.changes == ["Modified demo.py"]
    a.env.cancel_requested = lambda: True
    for name, args in [("bash", {"command": "false"}), ("run_test", {"runner": "pytest"})]:
        assert a.call_tool(ToolCall("b", name, args)).metadata["cancelled"]
    assert not a.memory.state.failures and not a.memory.state.tests
