import re
from contextlib import nullcontext
from pathlib import Path
from typing import Literal

from rich.console import Console
from rich.padding import Padding
from rich.segment import Segment
from rich.style import Style
from rich.text import Text

from litecode_agent.terminal.commands import COMMANDS, USER_ICON
from litecode_agent.terminal.theme import (
    ACCENT,
    AGENT_COLOR,
    ERROR_COLOR,
    NOTICE_COLOR,
    SUCCESS_COLOR,
    TEXT_COLOR,
    THEME,
    TOOL_COLOR,
    WARNING_COLOR,
)
from litecode_agent.terminal.theme import LitecodeMarkdown as Markdown

DisplayMode = Literal["default", "verbose", "quiet", "plain"]

console = Console(
    highlight=False,
    theme=THEME,
)


class AgentMarkdown(Markdown):
    def __rich_console__(self, console, options):
        for segment in super().__rich_console__(console, options):
            if segment.text == "◆ Agent:":
                yield Segment(segment.text, Style(color=AGENT_COLOR, bold=True), segment.control)
            else:
                yield segment


def notice_block(title: str, body: str = "", *, style: str = NOTICE_COLOR) -> Padding:
    text = Text(title.strip(), style=f"bold {style}")
    if body.strip():
        text.append("\n" + re.sub(r"\n{3,}", "\n\n", body.strip()), style=style)
    return Padding(text, (1, 0, 1, 2))


def model_label(model, *, resolved: bool = True) -> str:
    configured = getattr(model.config, "model_name", type(model).__name__)
    options = getattr(model.config, "model_kwargs", {})
    provider = (options.get("custom_llm_provider") if isinstance(options, dict) else None) or (
        configured.split("/", 1)[0] if "/" in configured else getattr(model, "provider", "unknown")
    )
    name = (getattr(model, "response_model", None) if resolved else None) or configured
    return name if name.startswith(provider + "/") else f"{provider}/{name}"


def message_parts(role: str, content: str, width: int, *, markdown: bool = True) -> list:
    label = f"{USER_ICON} User:" if role == "user" else "◆ Agent:"
    color = ACCENT if role == "user" else AGENT_COLOR
    block = (
        "\n" in content
        or Text(label + " " + content).cell_len > width
        or bool(re.match(r"\s*(?:#{1,6} |```|~~~|[-*+] |\d+\. |> |\|)", content))
    )
    if not block:
        parts = [
            AgentMarkdown("**◆ Agent:** " + content)
            if role != "user" and markdown
            else Text.assemble((label + " ", f"bold {color}"), (content, TEXT_COLOR if role == "user" else ""))
        ]
    else:
        body = (
            AgentMarkdown(content)
            if role != "user" and markdown
            else Text(content, style=TEXT_COLOR if role == "user" else "")
        )
        parts = [Text(label, style=f"bold {color}"), Text(""), Padding(body, (0, 0, 0, 2))]
    return parts


class TerminalUI:
    def __init__(self, mode: DisplayMode = "default", output: Console | None = None, *, markdown: bool = True):
        self.fullscreen = False
        self.mode = mode
        self.markdown = markdown
        self.console = output or (Console(highlight=False, no_color=True) if mode == "plain" else console)

    @property
    def verbose(self) -> bool:
        return self.mode == "verbose"

    def activity(self, message: str):
        return self.console.status(message) if self.mode in {"default", "verbose"} else nullcontext()

    def session(self, *, version: str, model: str, environment: str) -> None:
        if self.mode == "quiet":
            return
        self.console.print(f"[bold cyan]litecode[/bold cyan] [dim]v{version}[/dim]\n[dim]{model} · {environment}[/dim]")

    def notice(self, title: str, body: str = "", *, style: str = NOTICE_COLOR) -> None:
        self.console.print(notice_block(title, body, style=style))

    def config_sources(self, specs: list[str]) -> None:
        if self.verbose:
            self.console.print("[dim]Config: " + ", ".join(specs) + "[/dim]")

    def resumed(
        self, path: Path | str, *, messages: int, steps: int, cost: float | str, waiting_for_task: bool = False
    ) -> None:
        if self.mode != "quiet":
            exit_hint = "/quit exits" if self.fullscreen else "empty Enter exits"
            self.notice(
                "Session restored",
                f"{messages} messages   {steps} calls   {format_cost(cost)}\n{self._short_path(path)}"
                + (f"\nEnter a new task to continue · {exit_hint}" if waiting_for_task else ""),
            )

    def workspace(self, path: Path | str, *, sandbox: str, network: str) -> None:
        if self.mode != "quiet":
            self.console.print(Text(f"\nWorkspace  {self._short_path(path)}", style="dim"))
            self.console.print(Text(f"Sandbox    {sandbox} · network {network}", style="dim"))

    @staticmethod
    def _short_path(path: Path | str) -> str:
        path = Path(str(path))
        return str(Path("~") / path.relative_to(Path.home())) if path.is_relative_to(Path.home()) else str(path)

    def message(self, role: str, content: str) -> None:
        width = self.console.screen.message_width if self.fullscreen else self.console.width
        self.console.print()
        for part in message_parts(role, content, width, markdown=self.markdown and self.mode != "plain"):
            self.console.print(part)

    def task(self, task: str) -> None:
        if self.mode != "quiet" and task:
            self.message("user", task)

    def input_prompt(self, *, continuing: bool = False) -> None:
        if self.fullscreen:
            return
        self.console.print()
        if not continuing:
            self.console.print("[dim]Enter a task[/dim]")
        self.console.print(
            "[dim]Enter send · Esc+Enter newline · "
            + ("empty Enter exit · " if continuing else "")
            + "/help help[/dim]"
        )

    def command_help(self, *, multiline: bool = False) -> None:
        rows = "\n".join(f"{command.name:<11}  {command.description}" for command in COMMANDS)
        self.notice(
            "Commands",
            rows + "\n\n!command run shell directly   Delete ! return to Agent\n"
            "Enter send   Ctrl+J or Esc+Enter newline   Ctrl+V paste text/image   Esc Esc pause\n"
            + (
                "Ctrl+C copy / clear draft / stop task · Ctrl+D on empty input exits · Ctrl+Q quit\n"
                "@path Tab complete local paths · Shift+Enter newline · Ctrl+Z undo · /retry after a request failure"
                if self.fullscreen
                else "After completion: enter a new task, or empty Enter to finish."
            ),
        )

    def system(self, content: str) -> None:
        if self.verbose:
            self.console.print("\n[bold]System[/bold]")
            self.console.print(Markdown(content) if self.markdown and self.mode != "plain" else content, markup=False)

    def assistant(self, content: str, *, step: int, cost: float | str) -> None:
        if self.mode == "quiet" or not content.strip():
            return
        self.message("agent", content)
        if self.verbose:
            self.console.print(f"[dim]step {step} · {format_cost(cost)}[/dim]")

    def tool_call(self, name: str, summary: str) -> None:
        if self.mode != "quiet":
            self.console.print()
            self.console.print(
                Padding(Text(f"⚙ tool · {name}: {self._one_line(summary)}", style=TOOL_COLOR), (0, 0, 0, 2))
            )

    def feedback(self, content: str) -> None:
        if self.mode != "quiet":
            self.notice("Feedback", content)

    def tool_result(self, extra: dict) -> None:
        success = extra.get("returncode") == 0
        name = extra.get("tool_name", "tool")
        facts = self._result_facts(extra)
        children = extra.get("children", [])
        answered = sum(c.get("status") == "Answered" for c in children)
        partial = 0 < answered < len(children)
        if self.mode == "quiet" and success and not partial:
            return
        if children:
            facts.append(f"{answered}/{len(children)} answered")
        self.console.print(
            Padding(
                Text(
                    f"{'⚠' if partial else '✓' if success else '✗'} {name}"
                    + (f" · {' · '.join(facts)}" if facts else ""),
                    style=WARNING_COLOR if partial else SUCCESS_COLOR if success else ERROR_COLOR,
                ),
                (0, 0, 0, 2),
            )
        )
        for i, child in enumerate(children, 1):
            if child.get("status") != "Answered":
                self.console.print(
                    Text(f"    Investigator {i} · {child.get('status', 'unknown')}", style=WARNING_COLOR)
                )
        output = extra.get("raw_output", "").rstrip("\n")
        if output and (
            self.mode == "verbose" or not success or name in {"bash", "read_file", "search_code", "git_diff"}
        ):
            lines = Text.from_ansi(output).plain.splitlines()
            if success and not self.verbose and len(lines) > 6:
                lines = lines[:6] + [f"… {len(lines) - 6} more lines · --display verbose for full output"]
            self.console.print(Padding(Text("\n".join(lines), style=TOOL_COLOR), (0, 0, 0, 2)))
        if exception := extra.get("exception_info"):
            self.console.print(Padding(Text(exception, style=ERROR_COLOR), (0, 0, 0, 2)))

    def format_error(self, content: str, count: int, limit: int) -> None:
        self.notice(f"Tool call format error   {count}/{limit or '∞'}", content)

    def limits(self, *, steps: int, step_limit: int, cost: float | str, cost_limit: float) -> None:
        self.notice(
            "Limit reached", f"steps {steps}/{step_limit or '∞'} · cost {format_cost(cost)}/${cost_limit or '∞'}"
        )

    def compaction(self, omitted: int, kept_turns: int | None) -> None:
        if self.mode != "quiet":
            self.notice(
                "Context compacted",
                f"omitted {omitted} old messages" + (f" · kept {kept_turns} turns" if kept_turns else ""),
            )

    def final(
        self, extra: dict, content: str, *, elapsed: float | None = None, cost: float | str | None = None
    ) -> None:
        details = extra.get("submission_details", {})
        status = details.get("status") or extra.get("task_status") or extra.get("exit_status", "finished")
        color = (
            SUCCESS_COLOR
            if status in {"completed", "Submitted", "Success"}
            else WARNING_COLOR
            if status == "blocked"
            else ERROR_COLOR
        )
        summary = details.get("summary") or extra.get("submission") or content
        self.message("agent", summary or "")
        if tests := details.get("tests"):
            self.console.print("[bold]Tests[/bold] " + " · ".join(tests))
        if issues := details.get("remaining_issues"):
            self.console.print(Text.assemble(("Remaining ", f"bold {NOTICE_COLOR}"), " · ".join(issues)))

        facts = [str(status)]
        if elapsed is not None:
            facts.append(format_duration(elapsed))
        if cost is not None:
            facts.append(f"{format_cost(cost)}")
        self.console.print()
        self.console.print(Text(" · ".join(facts), style=color))

    def saved(self, path: Path | str) -> None:
        if self.mode != "quiet":
            self.notice("Saved", self._short_path(path))

    def exit_summary(
        self, *, name: str, model: str, elapsed: float, cost: float | str, calls: int, path: Path | None
    ) -> None:
        self.notice(
            "Session ended",
            f"Session       {name}\nModel         {model}\nElapsed       {format_duration(elapsed)} (this run)\n"
            f"Session cost  {format_cost(cost)}\nModel calls   {calls} (session total)\n"
            f"Saved to      {path.resolve() if path and path.is_file() else 'Not saved'}",
        )

    @staticmethod
    def _result_facts(extra: dict) -> list[str]:
        facts = []
        if duration := extra.get("duration"):
            facts.append(f"{duration:.2f}s")
        if "matches" in extra:
            facts.append(f"{extra['matches']} matches")
        for key in ("passed", "failed", "skipped"):
            if key in extra:
                facts.append(f"{extra[key]} {key}")
        if "changed_files" in extra:
            value = extra["changed_files"]
            facts.append(f"{len(value) if isinstance(value, list) else value} files")
        if extra.get("truncated"):
            facts.append("truncated")
        return facts

    @staticmethod
    def _one_line(value: str, limit: int = 160) -> str:
        value = " ↵ ".join(line.strip() for line in value.splitlines() if line.strip())
        return value if len(value) <= limit else value[: limit - 1] + "…"


__all__ = ["DisplayMode", "TerminalUI", "console"]


def format_cost(cost: float | str) -> str:
    return f"${cost:.4f}" if isinstance(cost, (int, float)) else cost


def format_duration(seconds: float) -> str:
    seconds = max(0, round(seconds, 1))
    if seconds < 60:
        return f"{seconds:.1f}s"
    hours, remainder = divmod(round(seconds), 3600)
    minutes, seconds = divmod(remainder, 60)
    return (f"{hours}h " if hours else "") + f"{minutes}m {seconds}s"
