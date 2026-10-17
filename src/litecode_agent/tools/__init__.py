"""The tool system: a `Tool` protocol, a `ToolRegistry` and the tools themselves."""

from litecode_agent.tools.registry import ToolRegistry, get_tool_class, get_tools, tool_spec
from litecode_agent.tools.types import (
    Tool,
    ToolArgumentError,
    ToolArguments,
    ToolCall,
    ToolContext,
    ToolError,
    ToolResult,
    Tools,
    UnknownToolError,
)

__all__ = [
    "Tool",
    "ToolArgumentError",
    "ToolArguments",
    "ToolCall",
    "ToolContext",
    "ToolError",
    "ToolRegistry",
    "ToolResult",
    "Tools",
    "UnknownToolError",
    "get_tool_class",
    "get_tools",
    "tool_spec",
]
