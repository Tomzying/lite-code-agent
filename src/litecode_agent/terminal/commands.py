"""Shared slash-command descriptions and mode presentation."""

from dataclasses import dataclass

from litecode_agent.terminal.theme import ACCENT, SHELL_COLOR


@dataclass(frozen=True)
class Command:
    name: str
    description: str


USER_ICON = "❯"


COMMANDS = (
    Command("/clear", "Save and start an empty session"),
    Command("/resume", "Restore a saved session by name or path"),
    Command("/model", "View or switch models"),
    Command("/name", "View or set the session name"),
    Command("/usage", "Show session token usage and costs"),
    Command("/status", "Show model, tools and session limits"),
    Command("/diff", "Show workspace changes (optional --staged)"),
    Command("/help", "Show commands and shortcuts"),
    Command("/quit", "Save session and exit"),
    Command("/login", "Connect a ChatGPT account"),
    Command("/logout", "Disconnect a ChatGPT account"),
    Command("/account", "Show ChatGPT connection status"),
)
MODES = {
    "auto": (USER_ICON, "agent", ACCENT, "Enter a task"),
    "human": ("$", "shell", SHELL_COLOR, "Enter a shell command"),
}


def is_path_input(text: str) -> bool:
    first = text.strip().split(maxsplit=1)
    return bool(first and first[0].startswith("/") and ("/" in first[0][1:] or "." in first[0]))


def matching_commands(text: str, *, recovery: bool = False) -> list[Command]:
    if not text.startswith("/") or any(c.isspace() for c in text):
        return []
    choices = (Command("/retry", "Retry the failed request"), *COMMANDS) if recovery else COMMANDS
    return [command for command in choices if command.name.startswith(text)]


PAUSE_INPUT = "\x00pause"
