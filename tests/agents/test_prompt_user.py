from io import StringIO

import pytest
from prompt_toolkit.application import create_app_session
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput
from prompt_toolkit.shortcuts import PromptSession
from rich.console import Console

from litecode_agent.agents.utils.prompt_user import _message_key_bindings, select_option
from litecode_agent.terminal import TerminalUI


@pytest.mark.parametrize(
    ("keys", "expected"),
    [
        ("first\r", "first"),
        ("first\x1b[27;2;13~second\r", "first\nsecond"),
        ("first\x1b[13;2usecond\r", "first\nsecond"),
        ("first\nsecond\r", "first\nsecond"),
        ("first\x1b\rsecond\r", "first\nsecond"),
    ],
)
def test_message_input_keys(keys: str, expected: str) -> None:
    with create_pipe_input() as input_pipe:
        session = PromptSession(
            multiline=True,
            key_bindings=_message_key_bindings(),
            input=input_pipe,
            output=DummyOutput(),
        )
        input_pipe.send_text(keys)
        assert session.prompt() == expected


@pytest.mark.parametrize(("keys", "expected"), [("\x0e\r", "two"), ("\x1b[B\x10\r", "one"), ("\x1b", "")])
@pytest.mark.parametrize(("kind",), [("model",), ("session",)])  # noqa: PT006
def test_plain_model_picker_keyboard_and_cancel(keys, expected, kind):
    with create_pipe_input() as pipe, create_app_session(input=pipe, output=DummyOutput()):
        pipe.send_text(keys)
        assert select_option(["one", "two", "three"], "one", kind=kind) == expected


def test_task_prompts_share_style_and_explain_exit() -> None:
    output = StringIO()
    ui = TerminalUI("plain", Console(file=output, no_color=True))
    ui.input_prompt()
    ui.input_prompt(continuing=True)
    rendered = output.getvalue()
    assert "Enter a task" in rendered and "empty Enter exit" in rendered
    assert rendered.count("Enter send · Esc+Enter newline") == 2
    assert "empty Enter exit" in rendered


def test_help_describes_bang_shell_input() -> None:
    output = StringIO()
    ui = TerminalUI("plain", Console(file=output, no_color=True))
    ui.command_help(multiline=True)
    assert "Ctrl+J or Esc+Enter" in output.getvalue()
    assert "/resume" in output.getvalue() and "/model" in output.getvalue()
    output.seek(0)
    output.truncate()
    ui.command_help()
    assert "!command run shell directly" in output.getvalue()
    assert "/confirm" not in output.getvalue() and "/shell" not in output.getvalue()
