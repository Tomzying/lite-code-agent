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


def matching_commands(text: str) -> list[Command]:
    if not text.startswith("/") or any(c.isspace() for c in text):
        return []
    return [command for command in COMMANDS if command.name.startswith(text)]


PAUSE_INPUT = "\x00pause"
