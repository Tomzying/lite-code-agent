import re
import shlex
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from litecode_agent.tools.types import ToolArguments, ToolContext, ToolResult
from litecode_agent.tools.utils import checked_path_command, execute_command, validate_workspace_path

Runner = Literal["pytest", "npm", "pnpm", "yarn", "go", "cargo"]
_UNSAFE_ARGUMENT_PARTS = (";", "&&", "||", "|", ">", "<", "`", "$(", "\n", "\r")


class RunTestArguments(ToolArguments):
    runner: Runner
    path: str = ""
    test_name: str = ""
    extra_args: list[str] = []
    timeout: int = Field(default=120, ge=1, le=1800)

    @field_validator("path")
    @classmethod
    def validate_path(cls, path: str) -> str:
        return validate_workspace_path(path) if path else path

    @field_validator("test_name", "extra_args")
    @classmethod
    def reject_shell_syntax(cls, value):
        values = value if isinstance(value, list) else [value]
        if any(part in item for item in values for part in _UNSAFE_ARGUMENT_PARTS):
            raise ValueError("shell operators are not allowed in test arguments")
        return value


class RunTestToolConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    max_chars: int = Field(default=12000, ge=1000, le=50000)


class RunTestTool:
    name = "run_test"
    description = "Run a supported test runner with structured, safely quoted arguments"
    arguments_model = RunTestArguments

    def __init__(self, *, config_class: type = RunTestToolConfig, **kwargs):
        self.config = config_class(**kwargs)

    def run(self, arguments: RunTestArguments, context: ToolContext) -> ToolResult:
        command = shlex.join(self.command(arguments))
        if arguments.path:
            command = checked_path_command(arguments.path, command)
        result = execute_command(context, command, timeout=arguments.timeout, max_chars=None)
        result.metadata |= {
            "runner": arguments.runner,
            "path": arguments.path,
            "test_name": arguments.test_name,
        }
        for key in ("passed", "failed", "skipped"):
            if matches := re.findall(rf"(\d+) {key}\b", result.output):
                result.metadata[key] = int(matches[-1])
        raw = result.output
        display_limit = min(self.config.max_chars, 6000)
        if arguments.runner == "pytest" and len(raw) > display_limit:
            evidence = []
            lines = raw.splitlines()
            for number, line in enumerate(lines, 1):
                if re.match(r"^(FAILED |ERROR |E\s+|.*(?:AssertionError|Error during collection))", line):
                    evidence.append(f"[log line {number}] {line[:500]}")
                    if len(evidence) >= 40:
                        break
            evidence_text = "\n".join(evidence)[: display_limit // 2]
            result.output = (
                "Test evidence (may be incomplete):\n"
                + evidence_text
                + "\n\nOutput tail:\n"
                + raw[-display_limit // 3 :]
            )
        else:
            result.output = raw[-display_limit:]
        result.metadata |= {"truncated": len(raw) > display_limit, "original_chars": len(raw)}
        return result

    @staticmethod
    def command(arguments: RunTestArguments) -> list[str]:
        if arguments.runner == "pytest":
            target = arguments.path + (f"::{arguments.test_name}" if arguments.test_name else "")
            return ["python", "-m", "pytest", *([target] if target else []), *arguments.extra_args]
        if arguments.runner in {"npm", "pnpm", "yarn"}:
            return [
                arguments.runner,
                "test",
                "--",
                *([arguments.path] if arguments.path else []),
                *arguments.extra_args,
            ]
        if arguments.runner == "go":
            return [
                "go",
                "test",
                arguments.path or "./...",
                *(["-run", arguments.test_name] if arguments.test_name else []),
                *arguments.extra_args,
            ]
        manifest = arguments.path if arguments.path.endswith("Cargo.toml") else f"{arguments.path}/Cargo.toml"
        return [
            "cargo",
            "test",
            *(["--manifest-path", manifest] if arguments.path else []),
            *([arguments.test_name] if arguments.test_name else []),
            *arguments.extra_args,
        ]


__all__ = ["RunTestArguments", "RunTestTool"]
