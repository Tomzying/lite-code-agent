import asyncio
import time

import pytest
from textual.containers import VerticalScroll
from textual.widgets import RichLog, Static

from litecode_agent.terminal.screen import ConversationScreen, TaskInput
from litecode_agent.terminal.theme import AGENT_COLOR, TOOL_COLOR


async def wait_for_input(screen):
    for _ in range(200):
        if screen.waiting:
            return
        await asyncio.sleep(0.01)
    raise AssertionError("Input did not become ready")


@pytest.mark.asyncio
async def test_task_timer_resets_on_submission_and_freezes_between_tasks(tmp_path):
    from litecode_agent.agents.interactive import InteractiveAgent
    from litecode_agent.environments.local import LocalEnvironment
    from litecode_agent.models.test_models import DeterministicModel, make_output

    agent = InteractiveAgent(DeterministicModel(outputs=[make_output("one", [], 0), make_output("two", [], 0)]),
                             LocalEnvironment(cwd=str(tmp_path)), system_template="system", instance_template="{{task}}",
                             cost_limit=0, mode="auto", output_path=tmp_path / "session.json")
    agent._start_time -= 1000
    before_first = time.monotonic()
    screen = ConversationScreen(lambda: agent.run("first"), lambda: "test")
    agent.ui.console = screen.output
    agent.ui.fullscreen = True
    async with screen.run_test(size=(80, 25)) as pilot:
        try:
            await wait_for_input(screen)
            assert agent._start_time >= before_first
            first_elapsed = agent.task_elapsed
            agent._start_time -= 1000
            await pilot.pause(0.05)
            assert agent.task_elapsed == first_elapsed
            before_second = time.monotonic()
            await pilot.press("s", "e", "c", "o", "n", "d", "enter")
            await wait_for_input(screen)
            assert agent._start_time >= before_second
            second_elapsed = agent.task_elapsed
            await pilot.pause(0.05)
            assert agent.task_elapsed == second_elapsed
        finally:
            screen.answers.put("/quit")
            await pilot.pause(0.1)
    screen.executor.shutdown(wait=True)


@pytest.mark.asyncio
async def test_activity_shows_nested_phases_and_does_not_reset_on_refresh():
    from threading import Event

    advance, finish = Event(), Event()

    def execute():
        with screen.output.status("Thinking…"):
            advance.wait(5)
            with screen.output.status("Compacting…"):
                finish.wait(5)
        return screen.request_input(input_kind="confirmation")

    screen = ConversationScreen(execute, lambda: "test")
    async with screen.run_test(size=(80, 25)) as pilot:
        try:
            await pilot.pause(0.1)
            indicator = screen.query_one("#activity", Static)
            screen.activity_started = time.monotonic() - 0.05
            frames = []
            for _ in range(4):
                screen.refresh_status()
                frames.append(indicator.content.plain.split("Thinking", 1)[1][:3])
                screen.activity_started -= 0.3
            assert frames == [".  ", ".. ", "...", ".  "]
            screen.activity_started -= 65
            started = screen.activity_started
            screen.set_activity("Thinking…")
            indicator = screen.query_one("#activity", Static)
            assert "Thinking" in indicator.content.plain and "1m 6s" in indicator.content.plain
            assert [span.style for span in indicator.content.spans] == [AGENT_COLOR, TOOL_COLOR]
            assert screen.activity_started == started
            advance.set()
            await pilot.pause(0.1)
            assert "Compacting" in indicator.content.plain and screen.activity_started > started
            finish.set()
            await wait_for_input(screen)
            assert screen.activity == "Waiting for confirmation…" and indicator.display
        finally:
            advance.set()
            finish.set()
            screen.answers.put("/quit")
            await pilot.pause(0.1)
    screen.executor.shutdown(wait=True)
    assert screen.result.result() == "/quit"


@pytest.mark.asyncio
@pytest.mark.parametrize(("width",), [(48,), (100,)])  # noqa: PT006
async def test_footer_keeps_workspace_and_model_primary_when_narrow(width):
    screen = ConversationScreen(lambda: screen.request_input(),
                                lambda: "plan/unknown cost · ≈ 20%/60k · auto | openai/gpt-6-sol",
                                details="~/Downloads/Workspace/a-very-long-project-name · Seatbelt · net blocked")
    async with screen.run_test(size=(width, 22)) as pilot:
        await wait_for_input(screen)
        await pilot.pause()
        primary = screen.query_one("#environment", Static)
        secondary = screen.query_one("#status", Static)
        primary_text, secondary_text = primary.content, secondary.content
        primary_region, secondary_region = primary.region, secondary.region
        await pilot.press("ctrl+c")
    screen.executor.shutdown(wait=True)
    assert screen.result.result() == "/quit"
    assert primary_text.plain.startswith("~/Downloads") and primary_text.plain.endswith("openai/gpt-6-sol")
    assert primary_text.cell_len == width and "\n" not in primary_text.plain
    assert "20%/60k" in secondary_text.plain and "Seatbelt" in secondary_text.plain
    assert primary_region.bottom <= secondary_region.y and primary_region.height == 1
    assert secondary_region.bottom <= 22


@pytest.mark.asyncio
async def test_fullscreen_input_confirmation_history_and_status():
    answers = []

    def execute():
        screen.output.print("Welcome")
        answers.append(screen.request_input())
        for index in range(60):
            screen.output.print(f"History {index}")
        answers.append(screen.request_input())
        screen.output.print("completed")
        answers.append(screen.request_input())
        return "saved"

    screen = ConversationScreen(execute, lambda: "$0.0014 · context ≈ 18%/57k · auto | test-model · medium")
    async with screen.run_test(size=(90, 30)) as pilot:
        await wait_for_input(screen)
        editor = screen.query_one(TaskInput)
        assert editor.region.bottom < screen.size.height
        await pilot.press("h", "i", "ctrl+j", "t", "enter")
        await wait_for_input(screen)
        assert answers == ["hi\nt"]
        await pilot.pause()
        history = screen.query_one("#history", VerticalScroll)
        assert history.max_scroll_y > 0
        await pilot.press("pageup")
        await pilot.pause()
        assert history.scroll_y < history.max_scroll_y
        assert "18%/57k" in str(screen.query_one("#status", Static).render())
        await pilot.press("enter")
        await wait_for_input(screen)
        await pilot.press("ctrl+c")
        await pilot.pause()
    screen.executor.shutdown(wait=True)
    assert screen.result.result() == "saved"
    assert answers == ["hi\nt", "", "/quit"]


@pytest.mark.asyncio
async def test_escape_newline_and_busy_stop():
    def execute():
        answer = screen.request_input()
        screen.call_from_thread(screen.action_stop)
        assert screen.interrupted.is_set()
        return answer

    screen = ConversationScreen(execute, lambda: "test")
    async with screen.run_test(size=(60, 20)) as pilot:
        await wait_for_input(screen)
        await pilot.press("a", "escape", "enter", "b", "enter")
        await pilot.pause()
    screen.executor.shutdown(wait=True)
    assert screen.result.result() == "a\nb"


@pytest.mark.asyncio
async def test_real_agent_continues_saves_and_restores_prompt_routing(tmp_path):
    from litecode_agent.agents.interactive import InteractiveAgent
    from litecode_agent.environments.local import LocalEnvironment
    from litecode_agent.models.test_models import DeterministicModel, make_output
    from litecode_agent.terminal.screen import screen_prompt

    agent = InteractiveAgent(
        DeterministicModel(outputs=[make_output("**First answer**", [], 0.01), make_output("Second answer", [], 0.02)]),
        LocalEnvironment(cwd=str(tmp_path)),
        system_template="You are a helpful assistant.",
        instance_template="{{ task }}",
        mode="auto",
        cost_limit=0,
        output_path=tmp_path / "session.json",
    )
    screen = ConversationScreen(lambda: agent.run("hello"), lambda: f"${agent.cost:.4f} · deterministic")
    agent.ui.console = screen.output
    agent.ui.fullscreen = True
    agent.stop_requested = screen.interrupted.is_set
    async with screen.run_test(size=(90, 30)) as pilot:
        await wait_for_input(screen)
        assert agent.cost == 0.01 and agent.last_request_tokens > 0
        assert "First answer" in "".join(line.text for line in screen.query_one(RichLog).lines)
        screen.save_screenshot(str(tmp_path / "screen.svg"))
        await pilot.press("n", "e", "x", "t", "enter")
        await wait_for_input(screen)
        assert agent.cost == 0.03 and agent.n_calls == 2
        await pilot.press("enter")
        await pilot.pause()
    screen.executor.shutdown(wait=True)
    assert screen.result.result()["submission"] == "Second answer"
    assert (tmp_path / "session.json").exists()
    assert screen_prompt.get() is None


@pytest.mark.asyncio
async def test_resumed_task_echoes_once_and_repeated_input_still_runs(tmp_path):
    from litecode_agent.agents.interactive import InteractiveAgent
    from litecode_agent.environments.local import LocalEnvironment
    from litecode_agent.models.test_models import DeterministicModel, make_output

    path = tmp_path / "session.json"
    agent = InteractiveAgent(
        DeterministicModel(outputs=[make_output("old answer", []), make_output("first", []), make_output("second", [])]),
        LocalEnvironment(cwd=str(tmp_path)),
        system_template="system",
        instance_template="{{task}}",
        mode="auto",
        confirm_exit=False,
        output_path=path,
    )
    agent.run("old task")
    trajectory = agent.serialize()
    agent.config.confirm_exit = True

    def execute():
        agent.restore_session(trajectory)
        agent.replay_history(trajectory["messages"])
        agent.ui.resumed(path, messages=len(trajectory["messages"]), steps=1, cost=0, waiting_for_task=True)
        task = agent._prompt_and_handle_slash_commands("")
        return agent.resume(trajectory, task, show_task=False)

    screen = ConversationScreen(execute, lambda: "auto")
    agent.ui.console = screen.output
    agent.ui.fullscreen = True
    async with screen.run_test(size=(100, 50)) as pilot:
        await wait_for_input(screen)
        restored = "\n".join(line.text for line in screen.query_one(RichLog).lines)
        assert "Session restored" in restored and "Enter a new task to continue" in restored
        await pilot.press("H", "e", "l", "l", "o", "enter")
        await wait_for_input(screen)
        rendered = "\n".join(line.text for line in screen.query_one(RichLog).lines)
        assert rendered.count("User: Hello") == 1
        assert rendered.index("Session restored") < rendered.index("User: Hello") < rendered.index("Agent: first")
        assert agent.n_calls == 2
        await pilot.press("H", "e", "l", "l", "o", "enter")
        await wait_for_input(screen)
        assert "".join(line.text for line in screen.query_one(RichLog).lines).count("User: Hello") == 2
        assert agent.n_calls == 3
        await pilot.press("enter")
        await pilot.pause()
    screen.executor.shutdown(wait=True)
    assert screen.result.result()["submission"] == "second"
    assert sum(bool(m.get("extra", {}).get("resume")) for m in agent.messages) == 1


@pytest.mark.asyncio
async def test_worker_exception_is_preserved():
    def execute():
        raise ValueError("visible failure")

    screen = ConversationScreen(execute, lambda: "test")
    async with screen.run_test(size=(60, 20)) as pilot:
        await pilot.pause()
    screen.executor.shutdown(wait=True)
    with pytest.raises(ValueError, match="visible failure"):
        screen.result.result()


@pytest.mark.asyncio
async def test_waiting_indicator_footer_layout_and_consistent_accent():
    from threading import Event

    from litecode_agent.terminal.screen import ACCENT

    finish = Event()

    def execute():
        with screen.output.status("Waiting for the model..."):
            finish.wait(5)
        return screen.request_input()

    screen = ConversationScreen(
        execute,
        lambda: "$0.001 · auto | example-model · medium",
        details="Workspace ~/project · Seatbelt · network blocked",
    )
    async with screen.run_test(size=(90, 30)) as pilot:
        await pilot.pause(0.2)
        activity = screen.query_one("#activity", Static)
        assert activity.display and "◆ Agent:" in str(activity.render())
        assert "s" in str(activity.render())
        editor = screen.query_one(TaskInput)
        assert not screen.query("#keys")
        assert screen.query_one("#status").region.y >= editor.region.bottom
        assert "~/project" in str(screen.query_one("#environment", Static).render())
        assert editor.parent.styles.border_top[1].hex.lower() == ACCENT.lower()
        assert not editor.disabled
        finish.set()
        await wait_for_input(screen)
        await pilot.pause()
        assert not activity.display
        await pilot.press("enter")
        await pilot.pause()
    screen.executor.shutdown(wait=True)
    assert screen.result.result() == ""


@pytest.mark.asyncio
async def test_compact_composer_shift_enter_and_history_draft(tmp_path):
    answers = []

    def execute():
        for _ in range(2):
            answers.append(screen.request_input())
        return answers

    screen = ConversationScreen(execute, lambda: "test", history_path=tmp_path / "history")
    async with screen.run_test(size=(80, 25)) as pilot:
        await wait_for_input(screen)
        await pilot.pause()
        editor = screen.query_one(TaskInput)
        assert editor.parent.region.height == 3
        await pilot.press("a", "shift+enter", "b")
        await pilot.pause()
        assert editor.text == "a\nb" and editor.parent.region.height == 4
        await pilot.press("enter")
        await wait_for_input(screen)
        await pilot.press("d", "up")
        assert editor.text == "a\nb"
        await pilot.press("down")
        assert editor.text == "d"
        await pilot.press("enter")
        await pilot.pause()
    screen.executor.shutdown(wait=True)
    assert screen.result.result() == ["a\nb", "d"]
    assert "a" in (tmp_path / "history").read_text()


@pytest.mark.asyncio
@pytest.mark.parametrize(("sequence", "key"), [("\x1b[13;2u", "shift+enter"), ("\x1b[27;2;13~", "shift+\r")])
async def test_real_shift_enter_sequences_and_balanced_margins(sequence, key):
    from textual._xterm_parser import XTermParser

    screen = ConversationScreen(lambda: screen.request_input(), lambda: "test")
    async with screen.run_test(size=(80, 25)) as pilot:
        await wait_for_input(screen)
        await pilot.press("a")
        editor = screen.query_one(TaskInput)
        for event in XTermParser()._sequence_to_key_events(sequence):
            assert event.key == key
            screen.post_message(event)
        await pilot.pause()
        assert editor.text == "a\n"
        composer = screen.query_one("#composer")
        assert composer.region.x == 0 and composer.region.right == 80
        assert editor.region.x == composer.region.x + 2
        await pilot.press("b", "enter")
        await pilot.pause()
    screen.executor.shutdown(wait=True)
    assert screen.result.result() == "a\nb"


@pytest.mark.asyncio
async def test_terminal_escape_return_bytes_newline_without_submission():
    from textual._xterm_parser import XTermParser

    screen = ConversationScreen(lambda: screen.request_input(), lambda: "test")
    async with screen.run_test(size=(80, 25)) as pilot:
        await wait_for_input(screen)
        await pilot.press("a")
        editor = screen.query_one(TaskInput)
        parser = XTermParser()
        events = list(parser.feed("\x1b\r"))
        assert [event.key for event in events] == ["ctrl+j"]
        for event in events:
            screen.post_message(event)
        await pilot.pause()
        assert editor.text == "a\n" and screen.waiting
        await pilot.press("b")
        for event in parser.feed("\r"):
            screen.post_message(event)
        await pilot.pause()
    screen.executor.shutdown(wait=True)
    assert screen.result.result() == "a\nb"


@pytest.mark.asyncio
async def test_startup_header_is_not_rendered_at_zero_widget_width():
    from litecode_agent.terminal import TerminalUI

    def execute():
        ui = TerminalUI(output=screen.output)
        ui.fullscreen = True
        ui.session(version="0.1.0", model="example-model", environment="sandbox", agent_mode="auto")
        ui.task("A short startup message")
        return screen.request_input()

    screen = ConversationScreen(execute, lambda: "test")
    async with screen.run_test(size=(169, 43)) as pilot:
        await wait_for_input(screen)
        await pilot.pause()
        lines = [line.text for line in screen.query_one(RichLog).lines]
        assert any("litecode v0.1.0" in line for line in lines)
        assert any("❯ User: A short startup message" in line for line in lines)
        assert screen.message_width == 168
        await pilot.press("enter")
        await pilot.pause()
    screen.executor.shutdown(wait=True)
    assert screen.result.result() == ""


@pytest.mark.asyncio
async def test_burst_output_follows_bottom_but_manual_history_stays_put():
    from rich.text import Text

    screen = ConversationScreen(lambda: screen.request_input(), lambda: "test")
    async with screen.run_test(size=(80, 25)) as pilot:
        await wait_for_input(screen)
        for index in range(120):
            screen.write_log(Text(f"line {index}"))
        await pilot.pause()
        history = screen.query_one("#history", VerticalScroll)
        assert history.is_vertical_scroll_end and screen.follow_latest
        await pilot.press("pageup")
        await pilot.pause()
        position = history.scroll_y
        assert not screen.follow_latest
        for index in range(40):
            screen.write_log(Text(f"new {index}"))
        await pilot.pause()
        assert history.scroll_y == position
        for _ in range(10):
            await pilot.press("pagedown")
        await pilot.pause()
        assert history.is_vertical_scroll_end and screen.follow_latest
        for index in range(40):
            screen.write_log(Text(f"last {index}"))
        await pilot.pause()
        assert history.is_vertical_scroll_end
        await pilot.press("enter")
        await pilot.pause()
    screen.executor.shutdown(wait=True)
    assert screen.result.result() == ""


@pytest.mark.asyncio
async def test_history_drag_copy_unicode_and_stop_without_selection():
    from rich.text import Text

    from litecode_agent.terminal.screen import SelectableHistory

    screen = ConversationScreen(lambda: screen.request_input(), lambda: "test")
    async with screen.run_test(size=(80, 25)) as pilot:
        await wait_for_input(screen)
        screen.write_log(Text("Hello 中文🙂 world"))
        screen.write_log(Text("Second line"))
        await pilot.pause()
        log = screen.query_one(SelectableHistory)
        await pilot.mouse_down(log, offset=(0, 0))
        await pilot.hover(log, offset=(6, 1))
        await pilot.mouse_up(log, offset=(6, 1))
        await pilot.pause()
        assert screen.screen.get_selected_text() == "Hello 中文🙂 world\nSecond "
        assert not screen.follow_latest
        selected = [
            segment
            for segment in log.render_line(0)
            if segment.style and segment.style.bgcolor and segment.style.bgcolor.get_truecolor().hex == "#164e73"
        ]
        assert selected and "Hello 中文🙂 world" in "".join(segment.text for segment in selected)
        assert all(
            segment.style.color.get_truecolor().hex == "#ffffff" and not segment.style.conceal for segment in selected
        )
        assert screen.clipboard == "Hello 中文🙂 world\nSecond "
        assert any(notification.message == "Copied" for notification in screen._notifications)
        await pilot.press("ctrl+c")
        assert screen.clipboard == "Hello 中文🙂 world\nSecond "
        assert not screen.interrupted.is_set() and screen.waiting
        await pilot.press("ctrl+shift+c")
        assert screen.clipboard == "Hello 中文🙂 world\nSecond "
        screen.clear_selection()
        await pilot.press("ctrl+c")
        await pilot.pause()
    screen.executor.shutdown(wait=True)
    assert screen.result.result() == "/quit"


@pytest.mark.asyncio
async def test_scrolled_history_selection_and_input_copy():
    from rich.text import Text

    screen = ConversationScreen(lambda: screen.request_input(), lambda: "test")
    async with screen.run_test(size=(60, 20)) as pilot:
        await wait_for_input(screen)
        for index in range(40):
            screen.write_log(Text(f"row {index:02d} 中文"))
        await pilot.pause()
        history = screen.query_one("#history", VerticalScroll)
        screen.follow_latest = False
        history.scroll_to(y=12, animate=False, immediate=True)
        await pilot.pause()
        # Pointer coordinates are in screen space while selection offsets are in the log.
        y = history.region.y + 1
        await pilot.mouse_down(offset=(0, y))
        await pilot.hover(offset=(6, y + 1))
        await pilot.mouse_up(offset=(6, y + 1))
        await pilot.pause()
        assert screen.screen.get_selected_text() == "row 13 中文\nrow 14 "
        await pilot.press("ctrl+shift+c")
        assert screen.clipboard == "row 13 中文\nrow 14 "
        screen.clear_selection()
        editor = screen.query_one(TaskInput)
        editor.load_text("draft 中文")
        editor.select_all()
        await pilot.press("ctrl+c")
        assert screen.clipboard == "draft 中文" and not screen.interrupted.is_set()
        await pilot.press("ctrl+q")
        await pilot.pause()
    screen.executor.shutdown(wait=True)
    assert screen.result.result() == "/quit"


@pytest.mark.asyncio
async def test_replacing_session_clears_screen_and_replays_only_target():
    def execute():
        screen.output.print("OLD SESSION")
        screen.request_input()
        screen.output.clear()
        screen.output.print("TARGET HISTORY")
        return screen.request_input()

    screen = ConversationScreen(execute, lambda: "test")
    async with screen.run_test(size=(90, 30)) as pilot:
        await wait_for_input(screen)
        assert "OLD SESSION" in "".join(line.text for line in screen.query_one(RichLog).lines)
        await pilot.press("enter")
        await pilot.pause(0.2)
        await wait_for_input(screen)
        history = "".join(line.text for line in screen.query_one(RichLog).lines)
        assert "TARGET HISTORY" in history and "OLD SESSION" not in history
        assert screen.query_one(TaskInput).text == "" and screen.follow_latest
        await pilot.press("enter")
        await pilot.pause(0.1)
    screen.executor.shutdown(wait=True)
