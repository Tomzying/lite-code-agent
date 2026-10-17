import json

import pytest
from textual.widgets import Static

from litecode_agent.agents.interactive import InteractiveAgent
from litecode_agent.environments.local import LocalEnvironment
from litecode_agent.exceptions import UserInterruption
from litecode_agent.models.litellm_model import LitellmModel
from litecode_agent.models.test_models import DeterministicModel, make_output
from litecode_agent.session import list_sessions, load_session, new_session_path, write_trajectory
from litecode_agent.terminal.commands import matching_commands
from litecode_agent.terminal.screen import ConversationScreen, TaskInput, screen_prompt


def make_agent(model=None, **kwargs):
    return InteractiveAgent(
        model or DeterministicModel(outputs=[]),
        LocalEnvironment(),
        system_template="system",
        instance_template="{{task}}",
        **kwargs,
    )


@pytest.mark.asyncio
async def test_menu_filters_navigates_and_mode_presentation():
    screen = ConversationScreen(lambda: screen.request_input(mode="human"), lambda: "test")
    async with screen.run_test(size=(90, 30)) as pilot:
        for _ in range(100):
            if screen.waiting:
                break
            await pilot.pause()
        editor = screen.query_one(TaskInput)
        assert str(screen.query_one("#prompt", Static).render()) == "$"
        assert editor.placeholder == "" and not screen.query_one("#composer").border_title
        assert not screen.query("#keys")
        await pilot.press("/")
        await pilot.pause()
        assert screen.query_one("#command-menu").display
        assert [c.name for c in screen.command_matches] == [
            "/clear",
            "/resume",
            "/model",
            "/name",
            "/auto",
            "/confirm",
            "/shell",
            "/help",
            "/quit",
            "/login",
            "/logout",
            "/account",
        ]
        await pilot.press("down", "down", "tab")
        await pilot.pause()
        assert editor.text == "/model" and screen.waiting
        await pilot.press("escape")
        await pilot.pause()
        assert not screen.query_one("#command-menu").display and screen.waiting
        editor.load_text("/conf")
        await pilot.pause()
        assert [c.name for c in screen.command_matches] == ["/confirm"]
        await pilot.press("enter")
        await pilot.pause()
        assert editor.text == "/confirm" and screen.waiting
        await pilot.press("enter")
        await pilot.pause()
    screen.executor.shutdown(wait=True)
    assert screen.result.result() == "/confirm"
    assert not matching_commands("hello /model") and not matching_commands("/model provider/name")


def test_dispatch_model_switch_and_response_adapter_preserve_state():
    a = make_agent(
        LitellmModel(model_name="offline/one"),
        model_options={"other-format": {"model_name": "offline/two", "model_class": "litellm_response"}},
    )
    a.messages = [{"role": "user", "content": "keep this"}]
    a.cost = 0.4
    for command, mode in [("/shell", "human"), ("/confirm", "confirm"), ("/auto", "auto")]:
        assert a.handle_command(command) == ("" if command == "/auto" else command) and a.config.mode == mode
    for old in ["/u", "/c", "/a", "/h", "/q", "/m"]:
        assert a.handle_command(old) == ""
    assert a.handle_command("/model offline/two") == "/model"
    assert a.model.config.model_name == "offline/two" and a.cost == 0.4
    assert a.messages == [{"role": "user", "content": "keep this"}]
    assert a.serialize()["model_changes"][0]["from"] == "offline/one"
    assert a.handle_command("/model other-format") == "/model"
    assert a.model.config.model_name == "offline/two"
    assert a.model.budget_style == "responses" and a.messages == [{"role": "user", "content": "keep this"}]


@pytest.mark.asyncio
@pytest.mark.parametrize(("cancel",), [("escape",), ("ctrl+c",)])  # noqa: PT006
async def test_model_picker_navigation_filter_confirmation_and_cancel(cancel):
    selected = []

    def execute():
        selected.append(screen.request_input(input_kind="model", choices=[f"proxy/model-{i}" for i in range(20)], selected="proxy/model-0"))
        selected.append(screen.request_input(input_kind="model", choices=["one", "two"], selected="one"))
        return screen.request_input()

    screen = ConversationScreen(execute, lambda: "test")
    async with screen.run_test(size=(90, 30)) as pilot:
        for _ in range(100):
            if screen.waiting:
                break
            await pilot.pause()
        assert len(screen.model_matches) == 20
        await pilot.press("down", "ctrl+n", "ctrl+p", "up", "ctrl+n", "enter")
        for _ in range(100):
            if screen.waiting and screen.model_choices == ["one", "two"]:
                break
            await pilot.pause()
        assert selected == ["proxy/model-1"] and screen.history == []
        await pilot.press("z")
        await pilot.pause()
        assert not screen.model_matches
        await pilot.press("enter")
        assert screen.waiting
        await pilot.press(cancel)
        for _ in range(100):
            if screen.waiting and screen.input_kind == "task":
                break
            await pilot.pause()
        assert selected == ["proxy/model-1", ""] and screen.waiting
        await pilot.press("o", "k", "enter")
        await pilot.pause()
    screen.executor.shutdown(wait=True)
    assert screen.result.result() == "ok" and screen.history == ["ok"]


def test_independent_sessions_validation_and_resume_signal(tmp_path):
    first, second = new_session_path(tmp_path), new_session_path(tmp_path)
    data = {"trajectory_format": "lite-code-agent-1", "messages": [{"role": "user", "content": "first"}]}
    write_trajectory(first, data)
    write_trajectory(second, data | {"messages": [{"role": "user", "content": "second"}]})
    write_trajectory(tmp_path / "sessions" / "broken.json", {})
    assert first != second and len(list_sessions(tmp_path)) == 2
    assert not list(first.parent.glob("*.tmp"))
    a = make_agent(output_path=first)
    selected = []
    a.resume_handler = selected.append
    assert a.handle_command("/resume " + str(first)) == ""
    assert a.handle_command("/resume " + str(tmp_path / "missing.json")) == ""
    with pytest.raises(UserInterruption) as error:
        a.handle_command("/resume " + str(second))
    assert selected[0].path == second.resolve()
    assert error.value.messages[0]["extra"]["exit_status"] == "SessionSwitched"


def test_completed_checkpoint_is_saved_before_next_prompt(tmp_path):
    path = tmp_path / "checkpoint.traj.json"
    a = make_agent(DeterministicModel(outputs=[make_output("done", [])]), output_path=path, mode="auto")
    checkpoints = []

    def next_input(*args, **kwargs):
        checkpoints.append(load_session(path))
        return ""

    token = screen_prompt.set(next_input)
    try:
        assert a.run("task")["task_status"] == "completed"
    finally:
        screen_prompt.reset(token)
    assert checkpoints[0].is_completed
    assert checkpoints[0].data["info"]["model_stats"]["api_calls"] == 1
    assert json.loads(path.read_text())["messages"][-1]["extra"]["task_status"] == "completed"


def test_switch_model_during_confirmation_cancels_old_call(tmp_path):
    from litecode_agent.models.test_models import DeterministicToolcallModel, make_toolcall_output

    call = {"tool_call_id": "call-1", "name": "bash", "arguments": {"command": "printf model-requeried"}}
    output = make_toolcall_output(
        "inspect",
        [
            {
                "id": "call-1",
                "type": "function",
                "function": {"name": "bash", "arguments": json.dumps(call["arguments"])},
            }
        ],
        [call],
    )
    a = make_agent(
        DeterministicToolcallModel(outputs=[output, make_output("done", [])]),
        mode="confirm",
        output_path=tmp_path / "run.json",
    )
    inputs = iter(["/model new-offline-model", "", ""])
    token = screen_prompt.set(lambda *args, **kwargs: next(inputs))
    try:
        assert a.run("task")["task_status"] == "completed"
    finally:
        screen_prompt.reset(token)
    results = [m for m in a.messages if m.get("role") == "tool"]
    assert len(results) == 2
    assert results[0]["extra"]["returncode"] == -1 and results[1]["extra"]["returncode"] == 0
    assert "model-requeried" in results[1]["content"]
    assert a.n_calls == 3 and a.cost == 3 and a.model.config.model_name == "new-offline-model"


def test_quit_after_completion_keeps_completed_status(tmp_path):
    path = tmp_path / "completed.json"
    a = make_agent(DeterministicModel(outputs=[make_output("done", [])]), output_path=path, mode="auto")
    token = screen_prompt.set(lambda *args, **kwargs: "/quit")
    try:
        assert a.run("task")["exit_status"] == "UserInterruption"
    finally:
        screen_prompt.reset(token)
    assert load_session(path).is_completed
    assert load_session(path).data["info"]["submission"] == "done"


@pytest.mark.asyncio
async def test_resume_picker_keeps_invalid_filters_and_duplicate_names_out_of_chat(tmp_path):
    first, second, current = (tmp_path / name for name in ("first.traj.json", "second.traj.json", "current.traj.json"))
    for path, model in ((first, "offline/first"), (second, "offline/second")):
        write_trajectory(path, {"trajectory_format": "lite-code-agent-1", "messages": [{"role": "user", "content": "old"}],
                                "session": {"title": "resume-selector-duplicate"},
                                "info": {"config": {"model": {"model_name": model}}}})
    agent = make_agent(output_path=current)
    agent.messages = [{"role": "user", "content": "current conversation"}]
    selected = []
    agent.resume_handler = selected.append

    def execute():
        assert agent.handle_command("/resume") == ""
        with pytest.raises(UserInterruption) as interrupted:
            agent.handle_command("/resume")
        return interrupted.value.messages[0]["extra"]["resume_path"]

    screen = ConversationScreen(execute, lambda: "test")
    agent.ui.console = screen.output
    async with screen.run_test(size=(120, 35)) as pilot:
        for _ in range(100):
            if screen.waiting:
                break
            await pilot.pause()
        editor = screen.query_one(TaskInput)
        assert screen.input_kind == "session" and "sessions" in editor.placeholder
        editor.load_text("no-matching-session-filter")
        await pilot.pause()
        assert not screen.model_matches
        await pilot.press("enter")
        await pilot.pause()
        assert screen.waiting and not selected and agent.n_calls == 0
        await pilot.press("escape")
        for _ in range(100):
            if screen.waiting and screen.model_choices:
                break
            await pilot.pause()
        editor.load_text("resume-selector-duplicate")
        await pilot.pause()
        assert len(screen.model_matches) == 2
        await pilot.press("ctrl+n", "ctrl+p")
        await pilot.pause()
        assert screen.model_index == 0
        if not screen.model_matches[0].endswith("offline/second"):
            await pilot.press("ctrl+n")
        number = screen.model_matches[screen.model_index].split(" · ", 1)[0]
        editor.load_text(number)
        await pilot.pause()
        assert len(screen.model_matches) == 1 and screen.model_matches[0].endswith("offline/second")
        await pilot.press("enter")
        await pilot.pause()
    screen.executor.shutdown(wait=True)
    assert screen.result.result() == str(second.resolve())
    assert selected[0].path == second.resolve() and agent.n_calls == 0
    assert screen.history == [] and agent.messages == [{"role": "user", "content": "current conversation"}]
