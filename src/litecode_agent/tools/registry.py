"""Tool lookup, schema generation, argument validation and dispatch."""

import copy
import importlib
from collections.abc import Iterable, Iterator
from typing import Literal

from pydantic import BaseModel, ValidationError

from litecode_agent.tools.types import Tool, ToolArgumentError, ToolCall, ToolContext, ToolResult, UnknownToolError

_TOOL_MAPPING = {
    "explore_codebase": "litecode_agent.tools.explore_codebase.ExploreCodebaseTool",
    "search_code": "litecode_agent.tools.search_code.SearchCodeTool",
    "read_file": "litecode_agent.tools.read_file.ReadFileTool",
    "edit_file": "litecode_agent.tools.edit_file.EditFileTool",
    "write_file": "litecode_agent.tools.write_file.WriteFileTool",
    "apply_patch": "litecode_agent.tools.apply_patch.ApplyPatchTool",
    "apply_unified_diff": "litecode_agent.tools.apply_unified_diff.ApplyUnifiedDiffTool",
    "run_test": "litecode_agent.tools.run_test.RunTestTool",
    "git_diff": "litecode_agent.tools.git_diff.GitDiffTool",
    "bash": "litecode_agent.tools.bash.BashTool",
    "update_memory": "litecode_agent.tools.update_memory.UpdateMemoryTool",
    "read_output": "litecode_agent.tools.read_output.ReadOutputTool",
}

DEFAULT_TOOL_CONFIGS = [
    {"type": name}
    for name in (
        "search_code",
        "read_file",
        "edit_file",
        "write_file",
        "apply_patch",
        "apply_unified_diff",
        "run_test",
        "git_diff",
        "bash",
        "update_memory",
        "read_output",
    )
]

SpecStyle = Literal["chat", "responses"]


def get_tool_class(spec: str) -> type[Tool]:
    """Resolve a short name (``bash``) or a full class path to a tool class.

    Both are accepted for the same reason as for models and environments: short names keep the
    YAML readable, full paths let a tool live outside this package without touching the mapping.
    """
    full_path = _TOOL_MAPPING.get(spec, spec)
    try:
        module_name, class_name = full_path.rsplit(".", 1)
        return getattr(importlib.import_module(module_name), class_name)
    except (ValueError, ImportError, AttributeError):
        raise ValueError(f"Unknown tool type: {spec} (resolved to {full_path}, available: {_TOOL_MAPPING})")


def tool_parameters_schema(tool: Tool) -> dict:
    """JSON schema of the tool's arguments, derived from its pydantic model."""
    schema = tool.arguments_model.model_json_schema()
    schema.pop("title", None)
    for prop in schema.get("properties", {}).values():
        prop.pop("title", None)
    return schema


def tool_spec(tool: Tool, *, style: SpecStyle = "chat") -> dict:
    """Schema handed to the LM. Chat completions nest under ``function``, the Responses API is flat."""
    spec = {"name": tool.name, "description": tool.description, "parameters": tool_parameters_schema(tool)}
    return {"type": "function", "function": spec} if style == "chat" else {"type": "function", **spec}


class ToolRegistry:
    """Holds the tools an agent may call, in a stable order."""

    def __init__(self, tools: Iterable[Tool] = ()):
        self._tools: dict[str, Tool] = {}
        for tool in tools:
            self.register(tool)

    def register(self, tool: Tool) -> None:
        if tool.name in self._tools:
            raise ValueError(f"Tool '{tool.name}' is already registered")
        self._tools[tool.name] = tool

    @property
    def names(self) -> list[str]:
        return list(self._tools)

    @property
    def configs(self) -> list[dict]:
        return [
            {
                "type": f"{tool.__class__.__module__}.{tool.__class__.__name__}",
                **(tool.config.model_dump(mode="json") if hasattr(getattr(tool, "config", None), "model_dump") else {}),
            }
            for tool in self
        ]

    def __contains__(self, name: str) -> bool:
        return name in self._tools

    def __iter__(self) -> Iterator[Tool]:
        return iter(self._tools.values())

    def __len__(self) -> int:
        return len(self._tools)

    def get(self, name: str) -> Tool:
        if name not in self._tools:
            raise UnknownToolError(f"Unknown tool {name!r}. Available tools: {', '.join(self.names) or '(none)'}.")
        return self._tools[name]

    def specs(self, *, style: SpecStyle = "chat") -> list[dict]:
        return [tool_spec(tool, style=style) for tool in self]

    def parse_arguments(self, call: ToolCall) -> BaseModel:
        """Validate the LM's raw arguments against the tool's arguments model."""
        try:
            return self.get(call.name).arguments_model.model_validate(call.arguments)
        except ValidationError as e:
            details = "; ".join(f"{'.'.join(map(str, err['loc'])) or '<root>'}: {err['msg']}" for err in e.errors())
            raise ToolArgumentError(f"Invalid arguments for tool {call.name!r}: {details}.")

    def execute(self, call: ToolCall, context: ToolContext) -> ToolResult:
        """Look up, validate and run. Raises ToolError for protocol mistakes made by the LM."""
        return self.get(call.name).run(self.parse_arguments(call), context)


def get_tools(configs: Iterable[dict] | None = None) -> ToolRegistry:
    """Build a registry from the ``tools:`` config section. ``None`` means "the defaults"."""
    if configs is None:
        configs = DEFAULT_TOOL_CONFIGS
    registry = ToolRegistry()
    for config in configs:
        config = copy.deepcopy(config)
        registry.register(get_tool_class(config.pop("type", ""))(**config))
    return registry


__all__ = ["ToolRegistry", "get_tool_class", "get_tools", "tool_parameters_schema", "tool_spec"]
