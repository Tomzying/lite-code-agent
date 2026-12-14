#!/usr/bin/env python3

"""This is the central entry point to the litecode-extra script. Use subcommands
to invoke other command line utilities like running on benchmarks, editing config,
inspecting trajectories, etc.
"""

import sys
from importlib import import_module

from rich.console import Console

subcommands = [
    ("litecode_agent.run.benchmarks.localization", ["localize"], "Compare file localization with read-only agents"),
    ("litecode_agent.run.utilities.auth", ["auth"], "Connect or disconnect a ChatGPT account"),
    (
        "litecode_agent.run.benchmarks.explicit_edit",
        ["edit-bench"],
        "Run the fixed Explicit Edit 24-task patch comparison",
    ),
    (
        "litecode_agent.run.benchmarks.multiharness",
        ["harness-bench"],
        "Compare harnesses on hidden-test Python exercises",
    ),
    ("litecode_agent.run.utilities.config", ["config"], "Manage the global config file"),
    ("litecode_agent.run.utilities.inspector", ["inspect", "i", "inspector"], "Run inspector (browse trajectories)"),
    ("litecode_agent.run.benchmarks.swebench", ["swebench"], "Evaluate on SWE-bench (batch mode)"),
    ("litecode_agent.run.benchmarks.swebench_single", ["swebench-single"], "Evaluate on SWE-bench (single instance)"),
    ("litecode_agent.run.benchmarks.programbench", ["programbench"], "Run on ProgramBench (batch mode)"),
]


def get_docstring() -> str:
    lines = [
        "This is the [yellow]central entry point for all extra commands[/yellow] from lite-code-agent.",
        "",
        "Available sub-commands:",
        "",
    ]
    for _, aliases, description in subcommands:
        alias_text = " or ".join(f"[bold green]{alias}[/bold green]" for alias in aliases)
        lines.append(f"  {alias_text}: {description}")
    return "\n".join(lines)


def main():
    args = sys.argv[1:]

    if len(args) == 0 or len(args) == 1 and args[0] in ["-h", "--help"]:
        return Console().print(get_docstring())

    for module_path, aliases, _ in subcommands:
        if args[0] in aliases:
            return import_module(module_path).app(args[1:], prog_name=f"litecode-extra {aliases[0]}")

    return Console().print(get_docstring())


if __name__ == "__main__":
    main()
