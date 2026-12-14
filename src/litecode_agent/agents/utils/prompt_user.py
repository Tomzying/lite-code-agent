import subprocess

from prompt_toolkit.completion import Completer, Completion
from prompt_toolkit.formatted_text.html import HTML
from prompt_toolkit.history import FileHistory
from prompt_toolkit.input.ansi_escape_sequences import ANSI_SEQUENCES
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.key_binding.key_processor import KeyPress
from prompt_toolkit.keys import Keys
from prompt_toolkit.shortcuts import PromptSession, choice
from prompt_toolkit.styles import Style

from litecode_agent import global_config_dir
from litecode_agent.terminal.clipboard import read_clipboard
from litecode_agent.terminal.commands import MODES, matching_commands
from litecode_agent.terminal.screen import screen_prompt
from litecode_agent.terminal.theme import SELECTION_BACKGROUND, SELECTION_FOREGROUND
from litecode_agent.terminal.ui import TerminalUI

_SHIFT_ENTER = {"\x1b[27;2;13~", "\x1b[13;2u"}
for sequence in _SHIFT_ENTER:
    ANSI_SEQUENCES[sequence] = Keys.ControlM


def _message_key_bindings() -> KeyBindings:
    bindings = KeyBindings()

    @bindings.add("enter", eager=True)
    def submit_or_newline(event) -> None:
        if event.key_sequence[-1].data in _SHIFT_ENTER:
            event.current_buffer.newline()
        else:
            event.current_buffer.validate_and_handle()

    @bindings.add("c-j", eager=True)
    def newline(event) -> None:
        event.current_buffer.newline()

    @bindings.add("c-v", eager=True)
    def paste_clipboard(event) -> None:
        try:
            event.current_buffer.insert_text(read_clipboard())
        except (OSError, ValueError, subprocess.TimeoutExpired) as error:
            TerminalUI().notice("Clipboard", str(error))

    @bindings.add("escape", "enter", eager=True)
    def escape_newline(event) -> None:
        event.current_buffer.newline()

    return bindings


class SlashCompleter(Completer):
    def get_completions(self, document, complete_event):
        for command in matching_commands(document.text_before_cursor):
            yield Completion(
                command.name, start_position=-len(document.text_before_cursor), display_meta=command.description
            )


class TaskHistory(FileHistory):
    def append_string(self, string: str) -> None:
        if not string.startswith("!"):
            super().append_string(string)


class LazyPromptSession:
    def __init__(self, *, multiline: bool = False):
        self.multiline = multiline
        self._session = None

    def prompt(self, *args, **kwargs) -> str:
        input_kind = kwargs.pop("input_kind", "task")
        if handler := screen_prompt.get():
            return handler(*args, input_kind=input_kind, **kwargs)
        if self._session is None:
            self._session = PromptSession(
                history=TaskHistory(global_config_dir / "interactive_history.txt"),
                multiline=self.multiline,
                completer=SlashCompleter(),
                complete_while_typing=True,
                key_bindings=_message_key_bindings() if self.multiline else None,
            )

        def prompt_message():
            mode = (
                "human"
                if input_kind in {"task", "pause"} and self._session.default_buffer.text.startswith("!")
                else "auto"
            )
            icon, _, color, _ = MODES[mode]
            return HTML(f'<style fg="{color}">{icon} </style>')

        return self._session.prompt(
            prompt_message,
            style=Style.from_dict(
                {"completion-menu.completion.current": f"bg:{SELECTION_BACKGROUND} {SELECTION_FOREGROUND}"}
            ),
            **kwargs,
        )


prompt_session = LazyPromptSession()
_multiline_prompt_session = LazyPromptSession(multiline=True)


def select_option(options: list[str], current: str = "", *, kind: str = "model") -> str:
    if handler := screen_prompt.get():
        return handler(input_kind=kind, choices=options, selected=current)
    bindings = KeyBindings()

    @bindings.add("c-n", eager=True)
    def next_model(event):
        event.app.key_processor.feed(KeyPress(Keys.Down), first=True)

    @bindings.add("c-p", eager=True)
    def previous_model(event):
        event.app.key_processor.feed(KeyPress(Keys.Up), first=True)

    @bindings.add("escape", eager=True)
    @bindings.add("c-c", eager=True)
    def cancel(event):
        event.app.exit(result="")

    return choice(
        f"Select {kind} · ↑↓ / Ctrl+N/P · Enter confirm · Esc cancel",
        options=[(name, name) for name in options],
        default=current if current in options else options[0],
        key_bindings=bindings,
    )


def _multiline_prompt(**kwargs) -> str:
    return _multiline_prompt_session.prompt("", **kwargs)
