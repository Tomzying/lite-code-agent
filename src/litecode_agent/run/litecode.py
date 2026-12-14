#!/usr/bin/env python3

"""Run lite-code-agent in your local environment. This is the default executable `litecode`."""

import os
import sys
import time
from copy import deepcopy
from pathlib import Path
from typing import Any

import typer

from litecode_agent import Environment, __version__, global_config_dir
from litecode_agent.agents import get_agent
from litecode_agent.agents.interactive import InteractiveAgent
from litecode_agent.agents.utils.prompt_user import _multiline_prompt
from litecode_agent.config import builtin_config_dir, get_config_from_spec
from litecode_agent.environments import get_environment
from litecode_agent.environments.local import LocalEnvironment
from litecode_agent.environments.sandbox import SandboxEnvironment
from litecode_agent.exceptions import UserInterruption
from litecode_agent.models import get_model
from litecode_agent.run.utilities.auth import account_action
from litecode_agent.run.utilities.config import configure_if_first_time
from litecode_agent.session import SessionError, load_session, new_session_path
from litecode_agent.terminal import TerminalUI
from litecode_agent.terminal.screen import ConversationScreen
from litecode_agent.terminal.ui import format_cost, model_label
from litecode_agent.tools import get_tools
from litecode_agent.utils.serialize import UNSET, recursive_merge

DEFAULT_CONFIG_FILE = Path(os.getenv("LITECODE_CONFIG_PATH", builtin_config_dir / "litecode.yaml"))


_HELP_TEXT = """Run lite-code-agent in your local environment.

[not dim]
Use --help to see common options and litecode-extra config for global settings.
[/not dim]
"""

_CONFIG_SPEC_HELP_TEXT = """Path to config files, filenames, or key-value pairs.

[bold red]IMPORTANT:[/bold red] [red]If you set this option, the default config file will not be used.[/red]
So you need to explicitly set it e.g., with [bold green]-c litecode.yaml <other options>[/bold green]

Multiple configs will be recursively merged. With --resume, only explicit options override saved settings.

Examples:

[bold red]-c model.model_kwargs.temperature=0[/bold red] [red]You forgot to add the default config file! See above.[/red]

[bold green]-c litecode.yaml -c model.model_kwargs.temperature=0.5[/bold green]

[bold green]-c litecode.yaml -c agent.cost_limit=5[/bold green]
"""

app = typer.Typer(rich_markup_mode="rich", add_completion=False)


def resolve_config(layers: list[dict]) -> dict:
    config = {}
    for layer in layers:
        config = recursive_merge(config, layer)
        if additions := config.pop("add_tools", None):
            config["tools"] = [*config.get("tools", []), *additions]
    model = config.get("model", {})
    if not model.get("model_name") and not model.get("model_class"):
        defaults = get_config_from_spec(builtin_config_dir / "chatgpt.yaml")
        config["model"] = recursive_merge(defaults["model"], model)
        config.setdefault("tools", defaults["tools"])
    return config


def _network_status(env: Environment) -> str:
    if isinstance(env, SandboxEnvironment):
        return "enabled" if env.config.network_access else "blocked"
    return "unmanaged" if type(env) is LocalEnvironment else "unknown"


# fmt: off
@app.command(help=_HELP_TEXT)
def main(
    model_name: str | None = typer.Option(None, "-m", "--model", help="Model to use",),
    model_class: str | None = typer.Option(None, "--model-class", help="Model class to use (e.g., 'litellm' or 'litecode_agent.models.litellm_model.LitellmModel')", rich_help_panel="Advanced"),
    agent_class: str | None = typer.Option(None, "--agent-class", help="Agent class to use (e.g., 'interactive' or 'litecode_agent.agents.interactive.InteractiveAgent')", rich_help_panel="Advanced"),
    environment_class: str | None = typer.Option(None, "--environment-class", help="Environment class to use (e.g., 'local' or 'litecode_agent.environments.local.LocalEnvironment')", rich_help_panel="Advanced"),
    unsafe_local: bool = typer.Option(False, "--unsafe-local", help="Explicitly run unrestricted local commands (no sandbox)"),
    task: str | None = typer.Option(None, "-t", "--task", help="Task/problem statement", show_default=False),
    cost_limit: float | None = typer.Option(None, "-l", "--cost-limit", help="Cost limit. Set to 0 to disable."),
    config_spec: list[str] = typer.Option([], "-c", "--config", help=_CONFIG_SPEC_HELP_TEXT),
    output: Path | None = typer.Option(None, "-o", "--output", help="Output trajectory file"),
    display: str | None = typer.Option(None, "--display", help="Output style: default, verbose, quiet, or plain"),
    resume: Path | None = typer.Option(None, "--resume", help="Resume a saved trajectory"),
    key_test: bool = typer.Option(False, "--key-test", help="Diagnose real Enter and Shift+Enter sequences without model calls"),
    no_tui: bool = typer.Option(False, "--no-tui", help="Use scrolling terminal output instead of the full-screen UI"),
    exit_immediately: bool = typer.Option(False, "--exit-immediately", help="Exit immediately when the agent wants to finish instead of prompting.", rich_help_panel="Advanced"),
) -> Any:
    # fmt: on
    if key_test is True:
        from litecode_agent.terminal.key_test import key_test as diagnose_keys

        return diagnose_keys()
    started = time.monotonic()

    # Build the config from the command line arguments
    session = None
    if isinstance(resume, Path):
        try:
            session = load_session(resume)
        except SessionError as e:
            raise typer.BadParameter(str(e), param_hint="--resume") from e
    if not session and not config_spec:
        config_spec = [str(DEFAULT_CONFIG_FILE)]
        if DEFAULT_CONFIG_FILE == builtin_config_dir / "litecode.yaml" and not isinstance(model_name, str) and not isinstance(model_class, str):
            config_spec.append(str(builtin_config_dir / "chatgpt.yaml"))
    configs = ([session.runtime_config()] if session else []) + [get_config_from_spec(spec) for spec in config_spec]
    configs.append({
        "run": {
            "task": task or UNSET,
        },
        "agent": {
            "agent_class": agent_class or UNSET,
            "cost_limit": cost_limit if cost_limit is not None else UNSET,
            "confirm_exit": False if exit_immediately is True else UNSET,
            "output_path": output if isinstance(output, Path) else UNSET,
            "display_mode": display if isinstance(display, str) else UNSET,
        },
        "model": {
            "model_class": model_class or UNSET,
            "model_name": model_name or UNSET,
        },
        "environment": {
            "environment_class": environment_class or UNSET,
        },
    })
    config = resolve_config(configs)
    if (config.get("model", {}).get("auth") or {}).get("type") != "chatgpt":
        configure_if_first_time()
    if session and not isinstance(output, Path):
        config.setdefault("agent", {})["output_path"] = session.path
    elif not config.setdefault("agent", {}).get("output_path"):
        config["agent"]["output_path"] = new_session_path(global_config_dir)
    ui = TerminalUI(config["agent"].get("display_mode", "default"))
    ui.config_sources(config_spec)

    screen = None
    pending_runtime = None

    def build_runtime(settings):
        runtime_model = get_model(config=settings.get("model", {}))
        environment = settings.get("environment", {}).copy()
        if unsafe_local is True:
            environment = {key: value for key, value in environment.items()
                           if key not in ("read_paths", "write_paths", "network_access", "read_only")}
            environment["environment_class"] = "local"
        elif environment.get("environment_class") in ("local", "litecode_agent.environments.local.LocalEnvironment"):
            raise ValueError("Unrestricted LocalEnvironment requires --unsafe-local. Use sandbox for local isolation.")
        runtime_env = get_environment(environment, default_type="sandbox")
        runtime_agent = get_agent(runtime_model, runtime_env, settings.get("agent", {}),
                                  tools=get_tools(settings.get("tools")), default_type="interactive")
        if isinstance(runtime_agent, InteractiveAgent):
            runtime_agent.resume_handler = prepare_session
            runtime_agent.auth_handler = lambda action, profile: account_action(
                action, profile or getattr(getattr(runtime_agent.model.config, "auth", None), "profile", "default"), notify=lambda text: runtime_agent.ui.notice("Account", text)
            )
            runtime_agent.clear_handler = prepare_clear
            if screen is not None:
                runtime_agent.ui.console = screen.output
                runtime_agent.ui.fullscreen = True
                runtime_agent.stop_requested = screen.interrupted.is_set
                runtime_agent.pause_requested = screen.pause_requested
        return runtime_model, runtime_env, runtime_agent, environment

    def prepare_session(selected):
        nonlocal pending_runtime
        settings = selected.runtime_config()
        settings.setdefault("agent", {})["output_path"] = selected.path
        settings["agent"]["display_mode"] = ui.mode
        settings["agent"]["confirm_exit"] = True
        runtime = build_runtime(settings)
        if not isinstance(runtime[2], InteractiveAgent):
            raise ValueError("This trajectory needs its dedicated run entry point.")
        runtime[2].restore_session(selected.data)
        pending_runtime = (selected, settings, runtime)

    def prepare_clear():
        nonlocal pending_runtime
        settings = deepcopy(config)
        settings.setdefault("agent", {})["output_path"] = new_session_path(global_config_dir)
        model_settings = agent.model.serialize()["info"]["config"]
        settings["model"] = model_settings["model"] | {"model_class": model_settings["model_type"]}
        settings["run"] = {}
        pending_runtime = (None, settings, build_runtime(settings))

    try:
        model, env, agent, env_config = build_runtime(config)
    except ValueError as error:
        raise typer.BadParameter(str(error)) from error
    if session and session.is_completed and not isinstance(task, str) and not isinstance(agent, InteractiveAgent):
        raise typer.BadParameter("A completed trajectory needs --task with the next task.", param_hint="--resume")

    def run_session():
        nonlocal model, env, agent, env_config, session, config, pending_runtime
        next_task = task if isinstance(task, str) else ""
        replace_display = session is not None
        while True:
            if replace_display:
                ui.console.clear()
            ui.session(
                version=__version__,
                model=getattr(getattr(agent.model, "config", None), "model_name", None)
                or type(agent.model).__name__,
                environment=env_config.get("environment_class") or type(env).__name__,
            )
            workspace = env.workspace if isinstance(env, SandboxEnvironment) else Path(env_config.get("cwd") or Path.cwd())
            sandbox = type(env).__name__
            if isinstance(env, SandboxEnvironment):
                sandbox = "Seatbelt · project read-only" if env.config.read_only else "Seatbelt · project writable"
            network = _network_status(env)
            ui.workspace(workspace, sandbox=sandbox, network=network)
            if screen is not None:
                screen.workspace = workspace.resolve() if isinstance(env, LocalEnvironment) else None
                screen.details = f"{ui._short_path(workspace)} · {sandbox} · net {network}"
                screen.call_from_thread(screen.query_one("#environment").update, screen.details)
            try:
                if session:
                    show_task = True
                    trajectory = session.data
                    stats = session.data.get("info", {}).get("model_stats", {})
                    agent.restore_session(session.data)
                    if isinstance(agent, InteractiveAgent):
                        agent.replay_history(session.messages)
                    ui.resumed(session.path, messages=len(session.messages),
                               steps=int(stats.get("api_calls", 0)), cost=agent.display_cost,
                               waiting_for_task=session.is_completed and not next_task)
                    if session.is_completed and not next_task:
                        next_task = agent._prompt_and_handle_slash_commands("", _multiline=True).strip()
                        show_task = screen is None
                        if not next_task:
                            return agent
                        trajectory = agent.serialize()
                    result = (agent.resume(trajectory, next_task, show_task=show_task)
                              if isinstance(agent, InteractiveAgent) else agent.resume(trajectory, next_task))
                else:
                    run_task = config.get("run", {}).get("task", UNSET)
                    show_task = screen is None or run_task is not UNSET
                    if run_task is UNSET:
                        ui.input_prompt()
                        run_task = (agent._prompt_and_handle_slash_commands("", _multiline=True).strip()
                                    if isinstance(agent, InteractiveAgent) else _multiline_prompt().strip())
                        if not run_task:
                            return agent
                    result = (agent.run(run_task, show_task=show_task)
                              if isinstance(agent, InteractiveAgent) else agent.run(run_task))
            except UserInterruption as error:
                result = error.messages[-1].get("extra", {})
                if result.get("exit_status") not in {"SessionSwitched", "SessionCleared"}:
                    if agent.messages and agent.messages[-1].get("role") != "exit":
                        agent.add_messages(*error.messages)
                        agent.save(agent.config.output_path)
                    return agent
            if pending_runtime is None or result.get("exit_status") not in {"SessionSwitched", "SessionCleared"}:
                return agent
            session, config, (model, env, agent, env_config) = pending_runtime
            pending_runtime = None
            next_task = ""
            replace_display = True

    if isinstance(agent, InteractiveAgent) and no_tui is not True and sys.stdin.isatty() and sys.stdout.isatty() and ui.mode in {"default", "verbose"}:
        def status():
            name = model_label(agent.model)
            requested = model_label(agent.model, resolved=False)
            options = getattr(agent.model.config, "model_kwargs", {}) or {}
            reasoning = options.get("reasoning_effort")
            if not reasoning and isinstance(options.get("reasoning"), dict):
                reasoning = options["reasoning"].get("effort")
            used = agent.last_request_tokens
            budget = agent.input_budget()
            context = f"Context ≈{used / budget:.0%}" if used is not None and budget else "Context —"
            facts = [format_cost(agent.display_cost), f"{agent.n_calls} calls", context]
            if requested != name:
                facts.append(f"requested {requested}")
            if reasoning:
                facts.append(f"reasoning {reasoning}")
            if callable(getattr(type(agent.model), "model_capabilities", None)) and "fallback" in agent.model.model_capabilities().source:
                facts.append("limits fallback")
            events = getattr(agent.model, "request_events", [])
            if events and screen and not screen.waiting and screen.activity.startswith("Thinking"):
                last = events[-1]
                if last.get("status") == "failed":
                    facts.insert(0, f"Attempt {last.get('attempt', 1)} failed · {last.get('http_status') or last.get('error_type')}")
                elif last.get("status") == "pending" and last.get("attempt", 1) > 1:
                    facts.insert(0, f"Retry {last.get('attempt', 1) - 1}")
            return " · ".join(facts) + f" | {name}"

        workspace = env.workspace if isinstance(env, SandboxEnvironment) else Path(env_config.get("cwd") or Path.cwd())
        sandbox = "Seatbelt" if isinstance(env, SandboxEnvironment) else type(env).__name__
        screen = ConversationScreen(
            run_session, status, details=f"{ui._short_path(workspace)} · {sandbox} · net {_network_status(env)}",
            history_path=global_config_dir / "interactive_history.txt",
        )
        screen.live_output = lambda: agent.live_output()
        ui.console = agent.ui.console = screen.output
        ui.fullscreen = agent.ui.fullscreen = True
        agent.stop_requested = screen.interrupted.is_set
        agent.pause_requested = screen.pause_requested
        screen.run()
        screen.executor.shutdown(wait=True)
        result = screen.result.result()
    else:
        result = run_session()
    TerminalUI(ui.mode).exit_summary(
        name=getattr(agent, "session_info", {}).get("title") or agent.extra_template_vars.get("task") or "Untitled",
        model=getattr(agent.model.config, "model_name", type(agent.model).__name__),
        elapsed=time.monotonic() - started,
        cost=agent.display_cost,
        calls=agent.n_calls,
        path=getattr(agent.config, "output_path", None),
    )
    return result


if __name__ == "__main__":
    app()
