"""Full-screen shell around the existing synchronous agent."""

import os
import re
import subprocess
import sys
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from queue import Queue
from threading import Event
from time import monotonic

from prompt_toolkit.history import FileHistory
from rich.console import Console
from rich.rule import Rule
from rich.style import Style
from rich.text import Text
from textual._ansi_sequences import ANSI_SEQUENCES_KEYS
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, VerticalScroll
from textual.keys import Keys
from textual.selection import Selection
from textual.strip import Strip
from textual.widgets import RichLog, Static, TextArea

from litecode_agent.terminal.clipboard import read_clipboard
from litecode_agent.terminal.commands import MODES, USER_ICON, is_path_input, matching_commands
from litecode_agent.terminal.theme import (
    ACCENT,
    AGENT_COLOR,
    BACKGROUND,
    MUTED_COLOR,
    SELECTION_BACKGROUND,
    SELECTION_FOREGROUND,
    TEXT_COLOR,
    THEME,
    TOOL_COLOR,
)
from litecode_agent.terminal.ui import format_duration, message_parts, notice_block

# Recognize ESC+Return before Textual drops ESC while decoding Alt+control keys.
if isinstance(ANSI_SEQUENCES_KEYS, dict):
    ANSI_SEQUENCES_KEYS["\x1b\r"] = (Keys.ControlJ,)

screen_prompt: ContextVar[Callable | None] = ContextVar("screen_prompt", default=None)


class ScreenConsole(Console):
    def __init__(self, screen: "ConversationScreen"):
        super().__init__(
            highlight=False,
            force_terminal=True,
            color_system="truecolor",
            theme=THEME,
        )
        self.screen = screen

    def print(self, *objects, **kwargs) -> None:
        self.width = self.screen.message_width
        with self.capture() as capture:
            super().print(*objects, **kwargs)
        self.screen.call_from_thread(self.screen.write_log, Text.from_ansi(capture.get().removesuffix("\n")))

    @contextmanager
    def status(self, status, **kwargs):
        previous = self.screen.activity
        self.screen.call_from_thread(self.screen.set_activity, str(status))
        try:
            yield
        finally:
            self.screen.call_from_thread(self.screen.set_activity, previous)

    def clear(self, home: bool = True) -> None:
        self.screen.call_from_thread(self.screen.reset_conversation)

    def rule(self, *args, **kwargs) -> None:
        self.screen.call_from_thread(self.screen.write_log, Rule(*args, **kwargs))


class SelectableHistory(RichLog):
    def get_selection(self, selection: Selection) -> tuple[str, str]:
        return selection.extract("\n".join(line.text for line in self.lines)), "\n"

    def selection_updated(self, selection: Selection | None) -> None:
        if selection is not None:
            self.app.follow_latest = False
        self.refresh()

    def render_line(self, y: int) -> Strip:
        scroll_x, scroll_y = self.scroll_offset
        row = scroll_y + y
        if row >= len(self.lines):
            return Strip.blank(self.scrollable_content_region.width, self.rich_style)
        text = Text.assemble(*[(segment.text, segment.style) for segment in self.lines[row]])
        if self.text_selection is not None and (span := self.text_selection.get_span(row)) is not None:
            start, end = span
            text.stylize(
                Style(color=SELECTION_FOREGROUND, bgcolor=SELECTION_BACKGROUND, reverse=False, conceal=False),
                start,
                len(text) if end == -1 else end,
            )
        return (
            Strip(text.render(self.app.console))
            .apply_style(self.rich_style)
            .apply_offsets(0, row)
            .crop_extend(scroll_x, scroll_x + self.scrollable_content_region.width, self.rich_style)
        )


class HistoryView(VerticalScroll):
    def _on_mouse_scroll_up(self, event) -> None:
        if not event.ctrl and not event.shift:
            self.app.follow_latest = False
        super()._on_mouse_scroll_up(event)

    def _on_mouse_scroll_down(self, event) -> None:
        super()._on_mouse_scroll_down(event)
        self.call_after_refresh(self.app.resume_at_bottom)

    def _on_scroll_to(self, message) -> None:
        self.app.follow_latest = False
        super()._on_scroll_to(message)
        self.call_after_refresh(self.app.resume_at_bottom)

    def _on_scroll_up(self, event) -> None:
        self.app.follow_latest = False
        super()._on_scroll_up(event)

    def _on_scroll_down(self, event) -> None:
        super()._on_scroll_down(event)
        self.call_after_refresh(self.app.resume_at_bottom)


class TaskInput(TextArea):
    BINDINGS = [
        Binding("enter", "submit", show=False, priority=True),
        Binding("shift+enter,alt+enter", "newline", show=False, priority=True),
        Binding("ctrl+j", "newline", show=False, priority=True),
        Binding("ctrl+v", "app.paste_clipboard", show=False, priority=True),
        Binding("ctrl+n", "next_input", show=False, priority=True),
        Binding("ctrl+p", "previous_input", show=False, priority=True),
        Binding("tab", "complete_command", show=False, priority=True),
        Binding("up", "previous_input", show=False, priority=True),
        Binding("down", "next_input", show=False, priority=True),
    ]

    def action_previous_input(self) -> None:
        if self.app.model_choices:
            self.app.move_model(-1)
            return
        if self.app.command_matches:
            self.app.move_command(-1)
            return
        if self.cursor_location[0] == 0:
            self.app.recall_input(-1)
        else:
            self.action_cursor_up()

    def action_next_input(self) -> None:
        if self.app.model_choices:
            self.app.move_model(1)
            return
        if self.app.command_matches:
            self.app.move_command(1)
            return
        if self.cursor_location[0] == self.document.line_count - 1:
            self.app.recall_input(1)
        else:
            self.action_cursor_down()

    def on_text_area_changed(self, event: TextArea.Changed) -> None:
        self.parent.styles.height = min(8, max(3, self.wrapped_document.height + 2))
        self.app.update_input_mode()
        self.app.update_command_menu()
        self.app.schedule_follow()

    def action_complete_command(self) -> None:
        self.app.complete_command()

    def action_submit(self) -> None:
        self.app.last_escape = 0.0
        if self.app.escape_newline:
            self.app.escape_newline = False
            self.insert("\n")
        else:
            self.app.submit_input()

    def on_key(self, event) -> None:
        if event.key == "shift+\r":
            event.stop()
            event.prevent_default()
            self.action_newline()
            return
        if event.key not in {"escape", "enter"}:
            self.app.escape_newline = False
            self.app.last_escape = 0.0

    def action_newline(self) -> None:
        self.insert("\n")


class ConversationScreen(App):
    ENABLE_COMMAND_PALETTE = False
    CSS = (
        f"$lc-background: {BACKGROUND};\n$lc-accent: {ACCENT};\n$lc-agent: {AGENT_COLOR};\n"
        f"$lc-text: {TEXT_COLOR};\n$lc-muted: {MUTED_COLOR};\n"
        """
    Screen, RichLog, Static, TextArea, Horizontal, VerticalScroll { background: $lc-background; }
    Screen { padding: 0; }
    #history { height: 1fr; scrollbar-size: 1 1; }
    #conversation { height: 1; padding: 0; overflow: hidden hidden; }
    #composer { height: 3; margin: 0; border-top: solid $lc-accent; border-bottom: solid $lc-accent; }
    #command-menu { height: auto; max-height: 12; padding: 1 2; margin-bottom: 1; }
    #prompt { width: 2; height: 1; color: $lc-accent; }
    #input, #input:focus { height: 1fr; width: 1fr; border: none; padding: 0; }
    #live { height: auto; max-height: 4; color: $lc-text; }
    #activity { height: 1; margin-top: 1; padding: 0; color: $lc-muted; text-style: bold; }
    #environment { height: 1; padding: 0; color: $lc-text; }
    #status { height: auto; max-height: 2; padding: 0; color: $lc-muted; }
    """
    )
    BINDINGS = [
        Binding("escape", "escape", show=False, priority=True),
        Binding("ctrl+c", "copy_or_stop", show=False, priority=True),
        Binding("ctrl+shift+c,super+c", "copy_selection", show=False, priority=True),
        Binding("ctrl+d", "end_input", show=False, priority=True),
        Binding("ctrl+q", "quit_session", show=False, priority=True),
        Binding("pageup", "history_up", show=False, priority=True),
        Binding("pagedown", "history_down", show=False, priority=True),
    ]

    def __init__(
        self, execute: Callable, status: Callable[[], str], *, details: str = "", history_path: Path | None = None
    ):
        super().__init__()
        self.execute = execute
        self.status = status
        self.details = details
        self.history_file = FileHistory(history_path) if history_path else None
        self.history = list(reversed(list(self.history_file.load_history_strings()))) if self.history_file else []
        self.history_index = len(self.history)
        self.draft = ""
        self.workspace: Path | None = None
        self.direct_command = False
        self.live_output: Callable[[], str] | None = None
        self.last_preview = ("", 0)
        self.activity = "Preparing…"
        self.activity_started = monotonic()
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.result = None
        self.answers: Queue[str] = Queue()
        self.follow_latest = True
        self.follow_pending = False
        self.waiting = False
        self.interrupted = Event()
        self.quitting = False
        self.pause_requested = Event()
        self.last_escape = 0.0
        self.escape_newline = False
        self.output = ScreenConsole(self)
        self.input_mode = "auto"
        self.input_kind = "task"
        self.command_matches = []
        self.command_index = 0
        self.dismissed_command = None
        self.model_choices = []
        self.model_matches = []
        self.model_index = 0

    @property
    def message_width(self) -> int:
        return max(1, (self.size.width or 80) - 1)

    def compose(self) -> ComposeResult:
        with HistoryView(id="history"):
            yield SelectableHistory(id="conversation", wrap=True, min_width=1)
            yield Static(id="live", markup=False)
            yield Static(id="activity", markup=False)
        yield Static(id="command-menu", markup=False)
        with Horizontal(id="composer"):
            yield Static(USER_ICON, id="prompt")
            yield TaskInput(id="input", placeholder="", read_only=True, show_cursor=False, highlight_cursor_line=False)
        yield Static(self.details, id="environment", markup=False)
        yield Static(id="status", markup=False)

    def on_mount(self) -> None:
        self.theme = "textual-dark"
        self.query_one("#command-menu").display = False
        self.query_one("#live").display = False
        self.set_interval(0.1, self.refresh_status)
        self.result = self.executor.submit(self.run_session)

    def run_session(self) -> None:
        token = screen_prompt.set(self.request_input)
        try:
            return self.execute()
        finally:
            screen_prompt.reset(token)
            self.call_from_thread(self.exit)

    def request_input(self, *args, **kwargs) -> str:
        if (kwargs.get("input_kind") == "stopped" or self.direct_command) and not self.quitting:
            self.interrupted.clear()
            self.pause_requested.clear()
        if self.interrupted.is_set():
            return "" if kwargs.get("input_kind") == "stopped" else "/quit"
        self.call_from_thread(
            self.enable_input,
            kwargs.get("input_kind", "task"),
            kwargs.get("choices"),
            kwargs.get("selected"),
        )
        return self.answers.get()

    def enable_input(
        self, input_kind: str = "task", choices: list[str] | None = None, selected: str | None = None
    ) -> None:
        self.direct_command = False
        self.last_escape = 0.0
        self.escape_newline = False
        self.input_mode = "auto"
        self.input_kind = input_kind
        self.model_choices = choices or []
        self.model_matches = self.model_choices[:]
        self.model_index = self.model_choices.index(selected) if selected in self.model_choices else 0
        self.waiting = True
        if input_kind == "pause":
            self.set_activity("Paused…")
        self.apply_input_mode()
        editor = self.query_one("#input", TaskInput)
        editor.disabled = False
        editor.read_only = False
        editor.show_cursor = True
        self.history_index = len(self.history)
        self.draft = ""
        editor.focus()
        self.update_command_menu()
        self.refresh_status()

    def submit_input(self) -> None:
        if not self.waiting:
            return
        editor = self.query_one("#input", TaskInput)
        text = editor.text
        selecting_model = bool(self.model_choices)
        shell_input = not selecting_model and self.input_kind in {"task", "pause", "stopped"} and text.startswith("!")
        if not selecting_model and not text.strip() and self.input_kind != "pause":
            return
        if self.input_kind == "recovery" and not text.strip().startswith("/"):
            self.notify("Choose /retry, /model or /quit. Your draft is still here.", severity="warning")
            return
        if shell_input and not text[1:].strip():
            return
        if selecting_model:
            if not self.model_matches:
                return
            text = self.model_matches[self.model_index]
        if self.command_matches and text not in {command.name for command in self.command_matches}:
            self.complete_command()
            return
        if (
            not selecting_model
            and text.strip()
            and not shell_input
            and text != "/quit"
            and (not self.history or text != self.history[-1])
        ):
            self.history.append(text)
            if self.history_file:
                self.history_file.append_string(text)
        self.command_matches = []
        self.model_choices = []
        self.model_matches = []
        self.query_one("#command-menu").display = False

        if (
            not selecting_model
            and not shell_input
            and text.strip()
            and (not text.lstrip().startswith("/") or is_path_input(text))
        ):
            self.write_log(Text(""))
            for part in message_parts("user", text, self.message_width, markdown=False):
                self.write_log(part)
        self.direct_command = shell_input or text.strip().split(" ", 1)[0] == "/diff"
        self._finish_input(text)

    def _finish_input(self, answer: str) -> None:
        self.waiting = False
        editor = self.query_one(TaskInput)
        editor.load_text("")
        editor.read_only = True
        editor.show_cursor = False
        self.set_activity("Working…")
        self.answers.put(answer)

    def apply_input_mode(self) -> None:
        icon, _, color, _ = MODES[self.input_mode]
        composer = self.query_one("#composer")
        composer.styles.border_top = ("solid", color)
        composer.styles.border_bottom = ("solid", color)
        self.query_one("#prompt", Static).update(Text(icon, style=color))
        hints = {
            "session": "Filter sessions by number or name…",
            "model": "Filter models…",
            "pause": "Enter to continue · type to redirect",
            "recovery": "/retry · /model · /quit",
            "stopped": "New task · /quit to exit",
        }
        default = "Task · / commands · ! shell" + (" · @path Tab" if self.workspace else "")
        self.query_one(TaskInput).placeholder = (
            "Shell command" if self.input_mode == "human" else hints.get(self.input_kind, default)
        )

    def update_input_mode(self) -> None:
        if not self.waiting or self.model_choices:
            return
        editor = self.query_one(TaskInput)
        mode = "human" if self.input_kind in {"task", "pause", "stopped"} and editor.text.startswith("!") else "auto"
        if mode != self.input_mode:
            self.input_mode = mode
            self.apply_input_mode()

    def update_command_menu(self) -> None:
        editor = self.query_one(TaskInput)
        if self.model_choices:
            query = editor.text.casefold()
            matches = [
                name
                for name in self.model_choices
                if (
                    name.split(" · ", 1)[0] == query
                    if self.input_kind == "session" and query.isdigit()
                    else query in name.casefold()
                )
            ]
            if matches != self.model_matches:
                self.model_index = 0
            self.model_matches = matches
            self.command_matches = []
            menu = self.query_one("#command-menu", Static)
            menu.display = True
            title = "Sessions" if self.input_kind == "session" else "Models"
            self.render_menu(title, matches, self.model_index)
            return
        previous = self.command_matches
        self.command_matches = (
            matching_commands(editor.text, recovery=self.input_kind == "recovery")
            if self.waiting and editor.text != self.dismissed_command
            else []
        )
        if editor.text != self.dismissed_command:
            self.dismissed_command = None
        if previous != self.command_matches:
            self.command_index = 0
        menu = self.query_one("#command-menu", Static)
        menu.display = bool(self.command_matches)
        if not self.command_matches:
            return
        self.command_index %= len(self.command_matches)
        self.render_menu(
            "Commands", [f"{cmd.name:<9} {cmd.description}" for cmd in self.command_matches], self.command_index
        )

    def render_menu(self, title: str, items: list[str], index: int) -> None:
        menu = self.query_one("#command-menu", Static)
        width = max(1, self.size.width - 6)
        count = min(8, max(1, self.size.height - self.query_one("#composer").region.height - 9))
        start = max(0, min(index - count // 2, len(items) - count))
        label = f"{title} {index + 1 if items else 0}/{len(items)} · ↑↓ select · Esc close"
        text = Text(label, style=MUTED_COLOR)
        text.truncate(width, overflow="ellipsis")
        for i in range(start, min(start + count, len(items))):
            style = f"bold {SELECTION_FOREGROUND} on {SELECTION_BACKGROUND}" if i == index else MUTED_COLOR
            row = Text(("❯ " if i == index else "  ") + items[i], style=style)
            row.truncate(width, overflow="ellipsis")
            text.append("\n").append_text(row)
        if not items:
            text.append("\nNo matching " + title.lower())
        menu.update(text)

    def move_command(self, direction: int) -> None:
        self.command_index = (self.command_index + direction) % len(self.command_matches)
        self.update_command_menu()

    def move_model(self, direction: int) -> None:
        if self.model_matches:
            self.model_index = (self.model_index + direction) % len(self.model_matches)
        self.update_command_menu()

    def complete_command(self) -> None:
        if self.command_matches:
            editor = self.query_one(TaskInput)
            editor.load_text(self.command_matches[self.command_index].name)
            editor.move_cursor(editor.document.end)
        elif self.workspace and not self.model_choices and self.input_mode == "auto":
            editor = self.query_one(TaskInput)
            row, col = editor.cursor_location
            line = editor.document.get_line(row)
            match = re.search(r"(?:^|\s)@([^\s]*)$", line[:col])
            if match and (not line[col:] or line[col].isspace()) and not editor.selected_text:
                self.complete_path(editor, match[1])

    def complete_path(self, editor: TaskInput, prefix: str) -> None:
        directory = self.workspace
        if directory is None or prefix.startswith("/") or "\x00" in prefix:
            return
        *parts, fragment = prefix.split("/")
        _, dirs, files = next(os.walk(directory), (None, [], []))
        for part in parts:
            if part.startswith(".") or part not in dirs or (directory / part).is_symlink():
                return
            directory /= part
            _, dirs, files = next(os.walk(directory), (None, [], []))
        matches = [
            name + suffix
            for names, suffix in ((dirs, "/"), (files, ""))
            for name in names
            if name.startswith(fragment)
            and not name.startswith(".")
            and name.isprintable()
            and not (directory / name).is_symlink()
        ]
        if not matches:
            self.notify("No matching workspace paths")
        elif suffix := os.path.commonprefix(matches)[len(fragment) :]:
            editor.insert(suffix)
        elif len(matches) > 1:
            self.notify("  ".join(sorted(matches)[:6]), title=f"{len(matches)} matches")

    def on_text_selected(self) -> None:
        if self.query_one(SelectableHistory).text_selection is not None:
            self.action_copy_selection()

    def action_copy_selection(self) -> None:
        if text := self.screen.get_selected_text():
            self.copy_to_clipboard(text)
        else:
            editor = self.query_one(TaskInput)
            if editor.selected_text:
                self.copy_to_clipboard(editor.selected_text)

    def action_paste_clipboard(self) -> None:
        if not self.waiting or self.input_kind not in {"task", "pause", "stopped"} or self.model_choices:
            return
        try:
            content = read_clipboard()
        except (OSError, ValueError, subprocess.TimeoutExpired) as error:
            self.write_log(notice_block("Clipboard", str(error)))
            return
        if content:
            self.query_one(TaskInput).insert(content)
        else:
            self.write_log(notice_block("Clipboard", "No text or image found. Copy something and retry."))

    def action_copy_or_stop(self) -> None:
        editor = self.query_one(TaskInput)
        if self.screen.get_selected_text() or editor.selected_text:
            self.action_copy_selection()
        else:
            self.action_stop()

    def copy_to_clipboard(self, text: str) -> None:
        super().copy_to_clipboard(text)
        if not self.is_headless and sys.platform == "darwin" and Path("/usr/bin/pbcopy").is_file():
            try:
                result = subprocess.run(["/usr/bin/pbcopy"], input=text, text=True, capture_output=True, timeout=2)
            except (OSError, subprocess.TimeoutExpired):
                self.notify("System clipboard unavailable; sent copy request to terminal.", severity="warning")
                return
            if result.returncode:
                self.notify("System clipboard unavailable; sent copy request to terminal.", severity="warning")
                return
        self.notify("Copied", timeout=2)

    def recall_input(self, direction: int) -> None:
        if not self.waiting:
            return
        editor = self.query_one("#input", TaskInput)
        if self.history_index == len(self.history):
            self.draft = editor.text
        self.history_index = max(0, min(len(self.history), self.history_index + direction))
        editor.load_text(self.history[self.history_index] if self.history_index < len(self.history) else self.draft)
        editor.move_cursor(editor.document.end)

    def reset_conversation(self) -> None:
        log = self.query_one("#conversation", RichLog)
        log.clear()
        log.styles.height = 1
        self.follow_latest = True
        self.follow_pending = False
        self.interrupted.clear()
        self.quitting = False
        self.pause_requested.clear()
        self.command_matches = []
        self.model_choices = []
        self.model_matches = []
        self.dismissed_command = None
        self.query_one("#command-menu").display = False
        self.query_one("#input", TaskInput).load_text("")
        self.query_one("#history", VerticalScroll).scroll_home(animate=False, immediate=True)

    def write_log(self, content) -> None:
        log = self.query_one("#conversation", RichLog)
        log.write(content, expand=isinstance(content, Rule))
        log.styles.height = max(1, len(log.lines))
        self.schedule_follow()

    def schedule_follow(self) -> None:
        if self.follow_latest and not self.follow_pending:
            self.follow_pending = True
            self.call_after_refresh(self.follow_after_layout)

    def follow_after_layout(self) -> None:
        self.follow_pending = False
        if self.follow_latest:
            self.query_one("#history", VerticalScroll).scroll_end(animate=False, immediate=True)

    def resume_at_bottom(self) -> None:
        self.follow_latest = self.query_one("#history", VerticalScroll).is_vertical_scroll_end

    def on_resize(self) -> None:
        self.schedule_follow()
        if self.waiting:
            self.update_command_menu()

    def set_activity(self, message: str) -> None:
        if self.interrupted.is_set():
            message = "Stopping…"
        elif self.pause_requested.is_set():
            message = "Pausing…"
        if message != self.activity:
            self.activity = message
            self.activity_started = monotonic()
        self.refresh_status()

    def refresh_status(self) -> None:
        preview = self.live_output() if self.live_output and not self.waiting else ""
        if self.last_preview != (preview, self.message_width):
            self.last_preview = (preview, self.message_width)
            live = self.query_one("#live", Static)
            live.display = bool(preview)
            text = Text(preview)
            if self.activity.startswith("Running explore_codebase"):
                text.no_wrap = True
                text.overflow = "ellipsis"
            else:
                text = Text("\n").join(text.wrap(self.console, max(1, self.message_width - 1))[-4:])
            live.update(text)
            self.schedule_follow()
        indicator = self.query_one("#activity", Static)
        visible = not self.waiting or self.input_kind == "pause"
        if indicator.display != visible:
            indicator.display = visible
            self.schedule_follow()
        if visible:
            elapsed = monotonic() - self.activity_started
            label = (
                self.activity
                if self.waiting
                else self.activity.rstrip("….") + f"{'.' * (1 + int(elapsed / 0.3) % 3):<3}"
            )
            indicator.update(
                Text.assemble(("◆ Agent: ", AGENT_COLOR), (f"{label}  {format_duration(elapsed)}", TOOL_COLOR))
            )

        state = "stopping" if self.interrupted.is_set() else "ready" if self.waiting else "working"
        left, separator, right = self.status().partition(" | ")
        suffix = (
            " · stopping"
            if state == "stopping"
            else " · pausing"
            if self.pause_requested.is_set()
            else " · paused"
            if self.waiting and self.input_kind == "pause"
            else ""
        )
        workspace, _, environment = self.details.partition(" · ")
        primary = Text(workspace, style=f"bold {ACCENT}")
        if separator:
            model = Text(right, style=f"bold {ACCENT}")
            width = max(1, self.size.width)
            model.truncate(max(1, width - min(16, width // 3) - 2), overflow="ellipsis")
            primary.truncate(max(1, width - model.cell_len - 2), overflow="ellipsis")
            primary.append(" " * max(2, width - primary.cell_len - model.cell_len))
            primary.append_text(model)
        self.query_one("#environment", Static).update(primary)
        text = Text(left + suffix + (f" · {environment}" if environment else ""), style=MUTED_COLOR)
        self.query_one("#status", Static).update(text)

    def action_escape(self) -> None:
        if self.model_choices:
            self.model_choices = []
            self.model_matches = []
            self.query_one("#command-menu").display = False
            self._finish_input("")
            return
        now = monotonic()
        if self.last_escape and now - self.last_escape <= 0.5:
            self.last_escape = 0.0
            self.escape_newline = False
            self.action_pause()
            return
        self.last_escape = now
        if self.command_matches:
            self.last_escape = 0.0
            self.dismissed_command = self.query_one(TaskInput).text
            self.update_command_menu()
        else:
            self.escape_newline = True

    def action_pause(self) -> None:
        editor = self.query_one(TaskInput)
        if self.waiting:
            editor.clear()
            self.dismissed_command = None
            self.update_command_menu()
            editor.focus()
            return
        self.pause_requested.set()
        self.set_activity("Pausing…")

    def action_end_input(self) -> None:
        if not self.waiting or self.query_one(TaskInput).text or self.model_choices:
            return
        if self.input_kind in {"task", "stopped"}:
            self._finish_input("")
        else:
            self.action_quit_session()

    def action_quit_session(self) -> None:
        self.quitting = True
        if self.waiting:
            self.interrupted.set()
            self._finish_input("/quit")
        else:
            self.interrupted.set()
            self.set_activity("Stopping…")

    def action_stop(self) -> None:
        if self.model_choices:
            self.action_escape()
            return
        if self.waiting:
            if self.query_one(TaskInput).text:
                self.action_pause()
            else:
                self.action_quit_session()
        else:
            self.interrupted.set()
            self.set_activity("Stopping…")

    def action_history_up(self) -> None:
        self.follow_latest = False
        self.query_one("#history", VerticalScroll).scroll_page_up(animate=False)

    def action_history_down(self) -> None:
        self.query_one("#history", VerticalScroll).scroll_page_down(animate=False)
        self.call_after_refresh(self.resume_at_bottom)
