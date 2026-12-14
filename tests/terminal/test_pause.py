import asyncio
import json
import shlex
from threading import Event

import pytest

from litecode_agent.agents.default import DefaultAgent
from litecode_agent.agents.interactive import InteractiveAgent
from litecode_agent.environments.local import LocalEnvironment
from litecode_agent.models.test_models import DeterministicToolcallModel, make_output, make_toolcall_output
from litecode_agent.session import load_session
from litecode_agent.terminal.screen import ConversationScreen, TaskInput


async def wait_kind(screen, kind):
    for _ in range(200):
        if screen.waiting and screen.input_kind == kind:
            return
        await asyncio.sleep(0.01)
    raise AssertionError(f"Input did not enter {kind} state")


def outputs(marker):
    args = {"command": "touch " + shlex.quote(str(marker))}
    action = {"tool_call_id": "pending-1", "name": "bash", "arguments": args}
    return [
        make_toolcall_output(
            "pending",
            [{"id": "pending-1", "type": "function", "function": {"name": "bash", "arguments": json.dumps(args)}}],
            [action],
        ),
        make_output("新的回复", []),
    ]


@pytest.mark.asyncio
async def test_double_escape_pauses_and_cancels_pending_tools(tmp_path):
    started, release = Event(), Event()

    class WaitingModel(DeterministicToolcallModel):
        def query(self, messages, **kwargs):
            if self.current_index == -1:
                started.set()
                assert release.wait(5)
            return super().query(messages, **kwargs)

    marker = tmp_path / "must-not-run"
    path = tmp_path / "run.json"
    agent = InteractiveAgent(
        WaitingModel(outputs=outputs(marker)),
        LocalEnvironment(),
        system_template="system",
        instance_template="{{task}}",
        output_path=path,
    )
    screen = ConversationScreen(lambda: agent.run("original task"), lambda: "$0 | offline")
    agent.ui.console = screen.output
    agent.ui.fullscreen = True
    agent.pause_requested = screen.pause_requested
    async with screen.run_test(size=(90, 30)) as pilot:
        for _ in range(200):
            if started.is_set():
                break
            await asyncio.sleep(0.01)
        assert started.is_set() and not screen.waiting
        await pilot.press("escape", "escape")
        assert screen.pause_requested.is_set()
        release.set()
        await wait_kind(screen, "pause")
        assert agent.n_calls == 1 and not marker.exists()
        assert screen.query_one(TaskInput).text == ""
        paused = load_session(path)
        tool_results = [m for m in paused.messages if m.get("role") == "tool"]
        assert len(tool_results) == 1 and tool_results[0]["extra"]["returncode"] == -1
        screen.query_one(TaskInput).load_text("改为只解释代码")
        await pilot.press("enter")
        await wait_kind(screen, "task")
        assert agent.n_calls == 2 and agent.cost == 2 and not marker.exists()
        assert any("改为只解释代码" in m.get("content", "") for m in agent.messages)
        await pilot.press("ctrl+d")
        await pilot.pause()
    screen.executor.shutdown(wait=True)
    assert screen.result.result()["task_status"] == "completed"
    assert load_session(path).is_completed


@pytest.mark.asyncio
async def test_double_escape_clears_draft_without_submitting():
    screen = ConversationScreen(lambda: screen.request_input(), lambda: "auto")
    async with screen.run_test(size=(70, 24)) as pilot:
        await wait_kind(screen, "task")
        editor = screen.query_one(TaskInput)
        editor.load_text("draft to replace")
        await pilot.press("escape", "escape")
        assert screen.waiting and editor.text == "" and not screen.pause_requested.is_set()
        assert screen.answers.empty()
        editor.load_text("replacement")
        await pilot.press("enter")
        await pilot.pause()
    screen.executor.shutdown(wait=True)
    assert screen.result.result() == "replacement"


def test_pause_between_tools_records_completed_and_cancelled_results(tmp_path):
    from litecode_agent.terminal.screen import screen_prompt
    from litecode_agent.tools import ToolRegistry
    from litecode_agent.tools.bash import BashTool

    pause = Event()

    class PausingBash(BashTool):
        def run(self, arguments, context):
            result = super().run(arguments, context)
            pause.set()
            return result

    marker = tmp_path / "must-not-run"
    calls = [
        {"tool_call_id": "first", "name": "bash", "arguments": {"command": "printf completed"}},
        {"tool_call_id": "second", "name": "bash", "arguments": {"command": "touch " + shlex.quote(str(marker))}},
    ]
    output = make_toolcall_output(
        "batch",
        [
            {
                "id": c["tool_call_id"],
                "type": "function",
                "function": {"name": "bash", "arguments": json.dumps(c["arguments"])},
            }
            for c in calls
        ],
        calls,
    )
    path = tmp_path / "batch.json"
    agent = InteractiveAgent(
        DeterministicToolcallModel(outputs=[output, make_output("done", [])]),
        LocalEnvironment(),
        tools=ToolRegistry([PausingBash()]),
        system_template="system",
        instance_template="{{task}}",
        output_path=path,
    )
    agent.pause_requested = pause
    answers = iter(["change direction", ""])
    checkpoints = []

    def answer(*args, **kwargs):
        if kwargs.get("input_kind") == "pause":
            checkpoints.append(load_session(path))
        return next(answers)

    token = screen_prompt.set(answer)
    try:
        assert agent.run("task")["task_status"] == "completed"
    finally:
        screen_prompt.reset(token)
    results = [m for m in checkpoints[0].messages if m.get("role") == "tool"]
    assert [m["extra"]["returncode"] for m in results] == [0, -1]
    assert not marker.exists() and agent.n_calls == 2


@pytest.mark.asyncio
async def test_ctrl_c_stops_batch_and_accepts_new_task(tmp_path):
    calls = [
        {"tool_call_id": "1", "name": "bash", "arguments": {"command": "printf finished"}},
        {
            "tool_call_id": "2",
            "name": "bash",
            "arguments": {"command": "printf partial; touch first; sleep 10; touch late"},
        },
        {"tool_call_id": "3", "name": "bash", "arguments": {"command": "touch second"}},
    ]
    batch = make_toolcall_output(
        "batch",
        [
            {
                "id": c["tool_call_id"],
                "type": "function",
                "function": {"name": "bash", "arguments": json.dumps(c["arguments"])},
            }
            for c in calls
        ],
        calls,
    )
    path = tmp_path / "stopped.json"
    agent = InteractiveAgent(
        DeterministicToolcallModel(outputs=[batch, make_output("done", [])]),
        LocalEnvironment(cwd=str(tmp_path)),
        system_template="system",
        instance_template="{{task}}",
        output_path=path,
        cost_limit=0,
    )
    screen = ConversationScreen(lambda: agent.run("first task"), lambda: "offline")
    agent.ui.console = screen.output
    agent.ui.fullscreen = True
    agent.stop_requested = screen.interrupted.is_set
    agent.pause_requested = screen.pause_requested
    async with screen.run_test(size=(80, 24)) as pilot:
        try:
            for _ in range(200):
                if (tmp_path / "first").exists():
                    break
                await asyncio.sleep(0.01)
            assert (tmp_path / "first").exists()
            await pilot.press("ctrl+c")
            await wait_kind(screen, "stopped")
            assert not (tmp_path / "second").exists() and agent.n_calls == 1
            results = [m for m in load_session(path).messages if m.get("role") == "tool"]
            assert [m["extra"]["returncode"] for m in results] == [0, -1, -1]
            assert results[1]["extra"]["cancelled"] and "partial" in results[1]["extra"]["raw_output"]
            assert not agent.execution_failures.records and not (tmp_path / "late").exists()
            await pilot.press("enter")
            assert screen.waiting and agent.n_calls == 1
            screen.query_one(TaskInput).load_text("next task")
            await pilot.press("enter")
            await wait_kind(screen, "task")
            assert agent.n_calls == 2 and load_session(path).is_completed
        finally:
            screen.answers.put("/quit")
            await pilot.pause()
    screen.executor.shutdown()
    assert screen.result.result()["submission"] == "done"


@pytest.mark.asyncio
async def test_cancel_manual_shell_returns_to_composer(tmp_path):
    agent = InteractiveAgent(
        DeterministicToolcallModel(outputs=[]),
        LocalEnvironment(cwd=str(tmp_path)),
        system_template="system",
        instance_template="{{task}}",
    )
    screen = ConversationScreen(lambda: agent._prompt_and_handle_slash_commands(""), lambda: "offline")
    agent.ui.console = screen.output
    agent.ui.fullscreen = True
    agent.stop_requested = screen.interrupted.is_set
    async with screen.run_test() as pilot:
        try:
            await wait_kind(screen, "task")
            screen.query_one(TaskInput).load_text("!touch ready; sleep 10")
            await pilot.press("enter")
            for _ in range(200):
                if (tmp_path / "ready").exists():
                    break
                await asyncio.sleep(0.01)
            assert (tmp_path / "ready").exists()
            await pilot.press("ctrl+c")
            await wait_kind(screen, "task")
            assert not screen.interrupted.is_set() and agent.env.cancel_requested is None
            await pilot.press("n", "enter")
        finally:
            screen.answers.put("/quit")
    screen.executor.shutdown()
    assert screen.result.result() == "n" and not agent.n_calls


@pytest.mark.parametrize(("agent_type",), [(DefaultAgent,), (InteractiveAgent,)])  # noqa: PT006
def test_deadline_stops_batch_before_next_tool(tmp_path, agent_type):
    calls = [
        {"name": "bash", "tool_call_id": str(i), "arguments": {"command": command}}
        for i, command in enumerate(["printf start; sleep 1.3", "touch late"])
    ]
    batch = make_toolcall_output(
        "batch",
        [
            {
                "id": c["tool_call_id"],
                "type": "function",
                "function": {"name": "bash", "arguments": json.dumps(c["arguments"])},
            }
            for c in calls
        ],
        calls,
    )
    agent = agent_type(
        DeterministicToolcallModel(outputs=[batch]),
        LocalEnvironment(cwd=str(tmp_path)),
        system_template="system",
        instance_template="{{task}}",
        wall_time_limit_seconds=1,
        step_limit=1,
    )
    assert agent.run("task")["exit_status"] == "TimeExceeded"
    results = [m["extra"] for m in agent.messages if m.get("role") == "tool"]
    assert len(results) == 2 and "start" in results[0]["raw_output"]
    assert results[1]["cancelled"] and not (tmp_path / "late").exists()


def test_failed_direct_shell_is_private(tmp_path):
    agent = InteractiveAgent(
        DeterministicToolcallModel(outputs=[]),
        LocalEnvironment(cwd=str(tmp_path)),
        system_template="system",
        instance_template="{{task}}",
        memory={"enabled": True},
    )
    agent.messages = [{"role": "system", "content": "sys"}, {"role": "user", "content": "task"}]
    agent._run_shell_command("printf canary-private; exit 1")
    assert "canary-private" not in json.dumps(agent.serialize()) and "canary-private" not in str(
        agent.context_messages()
    )
