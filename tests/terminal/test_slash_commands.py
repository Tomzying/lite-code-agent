import json
import subprocess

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
async def test_bang_switches_shell_presentation_and_slash_menu_omits_removed_commands():
    answers = []

    def execute():
        answers.append(screen.request_input())
        answers.append(screen.request_input())
        return answers

    screen = ConversationScreen(execute, lambda: "test")
    async with screen.run_test(size=(90, 30)) as pilot:
        for _ in range(100):
            if screen.waiting:
                break
            await pilot.pause()
        editor = screen.query_one(TaskInput)
        assert str(screen.query_one("#prompt", Static).render()) == "❯"
        assert "/ commands" in editor.placeholder and not screen.query_one("#composer").border_title
        assert not screen.query("#keys")
        await pilot.press("!")
        await pilot.pause()
        assert str(screen.query_one("#prompt", Static).render()) == "$"
        await pilot.press("backspace")
        await pilot.pause()
        assert str(screen.query_one("#prompt", Static).render()) == "❯"
        await pilot.press("!", "p", "w", "d", "enter")
        for _ in range(100):
            if screen.waiting and answers:
                break
            await pilot.pause()
        await pilot.press("/")
        await pilot.pause()
        assert screen.query_one("#command-menu").display
        assert [c.name for c in screen.command_matches] == [
            "/clear",
            "/resume",
            "/model",
            "/name",
            "/usage",
            "/status",
            "/diff",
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
        editor.load_text("/he")
        await pilot.pause()
        assert [c.name for c in screen.command_matches] == ["/help"]
        await pilot.press("enter")
        await pilot.pause()
        assert editor.text == "/help" and screen.waiting
        await pilot.press("enter")
        await pilot.pause()
    screen.executor.shutdown(wait=True)
    assert screen.result.result() == ["!pwd", "/help"]
    assert not matching_commands("hello /model") and not matching_commands("/model provider/name")


def test_dispatch_model_switch_and_response_adapter_preserve_state():
    a = make_agent(
        LitellmModel(model_name="offline/one"),
        model_options={"other-format": {"model_name": "offline/two", "model_class": "litellm_response"}},
    )
    a.messages = [{"role": "user", "content": "keep this"}]
    a.cost = 0.4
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
        selected.append(
            screen.request_input(
                input_kind="model", choices=[f"proxy/model-{i}" for i in range(20)], selected="proxy/model-0"
            )
        )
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
    a = make_agent(DeterministicModel(outputs=[make_output("done", [])]), output_path=path)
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


def test_quit_after_completion_keeps_completed_status(tmp_path):
    path = tmp_path / "completed.json"
    a = make_agent(DeterministicModel(outputs=[make_output("done", [])]), output_path=path)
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
        write_trajectory(
            path,
            {
                "trajectory_format": "lite-code-agent-1",
                "messages": [{"role": "user", "content": "old"}],
                "session": {"title": "resume-selector-duplicate"},
                "info": {"config": {"model": {"model_name": model}}},
            },
        )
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


def test_renaming_waiting_session_keeps_completed_checkpoint(tmp_path):
    path = tmp_path / "checkpoint.traj.json"
    agent = make_agent(DeterministicModel(outputs=[make_output("done", [])]), output_path=path)
    answers = iter(["/name renamed", "/status", "/usage", ""])
    checkpoints = []

    def next_input(*args, **kwargs):
        checkpoints.append(load_session(path))
        return next(answers)

    token = screen_prompt.set(next_input)
    try:
        assert agent.run("task")["submission"] == "done"
    finally:
        screen_prompt.reset(token)
    assert checkpoints[-1].title == "renamed"
    assert all(s.is_completed and s.data["info"]["submission"] == "done" for s in checkpoints)
    assert agent.n_calls == 1 and agent.handle_command("/Users/example/app.py review") is None
    assert agent.handle_command("/modle") == ""


def test_resume_omits_child_artifacts_but_accepts_explicit_path(tmp_path):
    main = new_session_path(tmp_path)
    child = main.with_suffix(".outputs") / "children" / "batch" / "0.traj.json"
    for path in (main, child):
        write_trajectory(
            path, {"trajectory_format": "lite-code-agent-1", "messages": [{"role": "user", "content": "hello"}]}
        )
    assert [s.path for s in list_sessions(tmp_path)] == [main.resolve()]
    assert load_session(child).path == child.resolve()


@pytest.mark.asyncio
@pytest.mark.parametrize(("width", "height"), [(80, 24), (44, 16)])
async def test_last_command_visible_and_draft_can_be_restored(width, height):
    screen = ConversationScreen(
        lambda: screen.request_input(),
        lambda: "Subscription · Context ≈20% | Luna",
        details="project · Seatbelt · net blocked",
    )
    async with screen.run_test(size=(width, height)) as pilot:
        try:
            await pilot.pause()
            await pilot.press("/", "up")
            await pilot.pause()
            visible = "\n".join(line.text for line in screen.screen._compositor.render_strips())
            assert "❯ /account" in visible and "Luna" in visible and "Seatbelt" in visible
            await pilot.press("escape", "ctrl+c")
            editor = screen.query_one(TaskInput)
            assert not editor.text and screen.waiting
            await pilot.press("ctrl+z")
            assert editor.text == "/"
        finally:
            screen.answers.put("/quit")
            await pilot.pause()
    screen.executor.shutdown()


def test_workspace_diff_is_local_to_ui(tmp_path):
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    path = tmp_path / "example"
    path.write_text("first\n")
    subprocess.run(["git", "add", "example"], cwd=tmp_path, check=True)
    path.write_text("second\n")
    agent = make_agent()
    agent.env.config.cwd = str(tmp_path)
    with agent.ui.console.capture() as output:
        agent.handle_command("/diff")
    assert "+second" in output.get() and "-first" in output.get()
    with agent.ui.console.capture() as output:
        agent.handle_command("/diff --staged")
        agent.handle_command("/diff ; touch unexpected")
    assert "+first" in output.get() and "+second" not in output.get() and "Usage" in output.get()
    assert not (tmp_path / "unexpected").exists() and not agent.messages and not agent.n_calls


@pytest.mark.asyncio
async def test_tab_completes_workspace_paths_only(tmp_path):
    root = tmp_path / "project"
    (root / "source").mkdir(parents=True)
    (root / "source" / "中文.py").write_text("private contents")
    (root / ".env").touch()
    (root / "outside").symlink_to(tmp_path, target_is_directory=True)
    screen = ConversationScreen(lambda: screen.request_input(), lambda: "test")
    screen.workspace = root
    async with screen.run_test() as pilot:
        try:
            for _ in range(100):
                if screen.waiting:
                    break
                await pilot.pause()
            editor = screen.query_one(TaskInput)
            for prefix in ("@.e", "@outside/proj", "@../proj", "email@so", "@" + "a" * 1025 + "/"):
                editor.load_text(prefix)
                editor.move_cursor(editor.document.end)
                await pilot.press("tab")
                assert editor.text == prefix
            editor.load_text("检查 @so")
            editor.move_cursor(editor.document.end)
            await pilot.press("tab", "tab")
            assert editor.text == "检查 @source/中文.py"
            await pilot.press("enter")
        finally:
            screen.answers.put("/quit")
    screen.executor.shutdown()
    assert screen.result.result() == "检查 @source/中文.py"


def test_bad_sessions_are_skipped_and_draft_title_does_not_overwrite(tmp_path):
    from litecode_agent.session import SessionError

    path = new_session_path(tmp_path)
    saved = {"trajectory_format": "lite-code-agent-1", "messages": [{"role": "user", "content": "keep"}]}
    write_trajectory(path, saved)
    agent = make_agent(output_path=path)
    agent.handle_command("/name draft")
    assert agent.session_info["title"] == "draft" and load_session(path).title == "keep"
    for data in (
        b"\xff",
        json.dumps(saved | {"session": None}).encode(),
        json.dumps(saved | {"info": {"config": None}}).encode(),
    ):
        bad = new_session_path(tmp_path)
        bad.write_bytes(data)
        with pytest.raises(SessionError):
            load_session(bad)
    assert [s.title for s in list_sessions(tmp_path)] == ["keep"]


def test_restore_refreshes_only_builtin_tool_instructions(tmp_path):
    from litecode_agent.config import get_config_from_spec
    from litecode_agent.tools import get_tools

    for template in (get_config_from_spec("litecode.yaml")["agent"]["system_template"], "custom system"):
        agent = InteractiveAgent(
            DeterministicModel(outputs=[make_output("done", [])]),
            LocalEnvironment(cwd=str(tmp_path)),
            system_template=template,
            instance_template="{{task}}",
            tools=get_tools([{"type": "apply_patch"}]),
            confirm_exit=False,
        )
        agent.run("first")
        saved = agent.serialize()
        agent.tools = get_tools([{"type": "edit_file"}])
        agent.restore_session(saved)
        prompt = agent.context_messages()[0]["content"]
        if template == "custom system":
            assert prompt == template
        else:
            assert "apply_patch" in saved["messages"][0]["content"]
            assert "edit_file" in prompt and "apply_patch" not in prompt
