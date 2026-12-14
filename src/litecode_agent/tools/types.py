"""Core types of the tool system: `ToolCall`, `ToolContext`, `ToolResult` and the `Tool` protocol.

The flow is always the same::

    LM tool call -> ToolCall -> ToolRegistry -> Tool.run(arguments, context) -> ToolResult -> role=tool message

`ToolCall.arguments` is the only untyped dict in that chain: it is whatever the LM sent us.
The registry turns it into the tool's `arguments_model` before any tool code sees it.
"""

import json
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, TypeAlias, runtime_checkable

from pydantic import BaseModel, ConfigDict

from litecode_agent.protocols import Environment

if TYPE_CHECKING:
    from litecode_agent.agents.default import DefaultAgent
    from litecode_agent.memory import Memory
    from litecode_agent.tools.output_store import OutputStore


class ToolError(Exception):
    """The LM used the tool interface wrongly. Recoverable: the LM is told and can retry.

    A bug inside a tool implementation must *not* raise this -- let it propagate so it is not
    silently presented to the LM as a normal execution failure.
    """


class UnknownToolError(ToolError):
    """The LM called a tool that is not registered."""


class ToolArgumentError(ToolError):
    """The LM called a registered tool with arguments that do not validate."""


class ToolArguments(BaseModel):
    """Base model for tool arguments. Unknown fields are protocol errors, not ignored input."""

    model_config = ConfigDict(extra="forbid")


@dataclass(frozen=True)
class ToolCall:
    """A tool call, normalized away from any provider's response format."""

    id: str
    name: str
    arguments: dict[str, Any]

    @classmethod
    def from_action(cls, action: dict) -> "ToolCall":
        """Build a call from the action dict a model parser produced (and a trajectory stores).

        Actions stay plain dicts so they remain json-serializable; ``{"command": ...}`` without a
        name comes from the regex-based models and from commands the user typed themselves.
        """
        if "name" in action:
            return cls(id=action.get("tool_call_id") or "", name=action["name"], arguments=action.get("arguments", {}))
        return cls(id=action.get("tool_call_id") or "", name="bash", arguments={"command": action["command"]})

    @property
    def text(self) -> str:
        """One-line rendering, used for confirmation prompts and whitelist matching."""
        if isinstance(command := self.arguments.get("command"), str):
            return command
        if self.name in {"apply_patch", "apply_unified_diff"} and isinstance(patch := self.arguments.get("patch"), str):
            return f"{self.name} ({len(patch)} characters)"
        rendered = f"{self.name} {json.dumps(self.arguments, ensure_ascii=False)}"
        return rendered if len(rendered) <= 500 else rendered[:497] + "..."


@dataclass
class ToolContext:
    """Everything a tool is allowed to reach out to. Tools never create their own environment."""

    environment: Environment
    workspace: str | Path = ""
    memory: "Memory | None" = None
    output_store: "OutputStore | None" = None
    parent: "DefaultAgent | None" = None


@dataclass
class ToolResult:
    """The result of one tool call.

    `success=False` means an expected failure (non-zero exit code, failing tests, ...): the agent
    loop continues and the LM gets to see and fix it.
    """

    output: str
    success: bool
    returncode: int = 0
    error: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
    raw_output: str | None = field(default=None, repr=False)

    def to_observation(self) -> dict[str, Any]:
        """Render to the dict shape that the model's observation templates consume."""
        return {
            "output": self.output,
            "returncode": self.returncode,
            "exception_info": self.error,
            "extra": self.metadata,
        }


@runtime_checkable
class Tool(Protocol):
    """A tool the LM can call. `arguments_model` is the single source of truth for the schema."""

    name: str
    description: str
    arguments_model: type[BaseModel]

    def run(self, arguments: BaseModel, context: ToolContext) -> ToolResult: ...


Tools: TypeAlias = Iterable[Tool]
"""What a model is handed to build its tool specs -- any iterable of tools, e.g. a `ToolRegistry`."""


__all__ = [
    "Tool",
    "ToolArgumentError",
    "ToolArguments",
    "ToolCall",
    "ToolContext",
    "ToolError",
    "ToolResult",
    "Tools",
    "UnknownToolError",
]
