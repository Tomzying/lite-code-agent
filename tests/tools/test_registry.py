from typing import Any

import pytest
from pydantic import BaseModel

from litecode_agent.exceptions import Submitted
from litecode_agent.tools import (
    ToolArgumentError,
    ToolArguments,
    ToolCall,
    ToolContext,
    ToolRegistry,
    UnknownToolError,
    get_tool_class,
    get_tools,
)
from litecode_agent.tools.bash import BashTool


class RecordingEnvironment:
    def __init__(self, outputs: list[dict] | None = None):
        self.config = {}
        self.calls: list[tuple[dict, str, int | None]] = []
        self.outputs = outputs or [{"output": "ok\n", "returncode": 0, "exception_info": ""}]

    def execute(self, action: dict, cwd: str = "", *, timeout: int | None = None) -> dict[str, Any]:
        self.calls.append((action, cwd, timeout))
        return self.outputs[len(self.calls) - 1]

    def get_template_vars(self, **kwargs) -> dict[str, Any]:
        return kwargs

    def serialize(self) -> dict:
        return {}


class EmptyArguments(ToolArguments):
    pass


class BrokenTool:
    name = "broken"
    description = "Raise an internal error"
    arguments_model = EmptyArguments

    def run(self, arguments: BaseModel, context: ToolContext):
        raise RuntimeError("tool bug")


def test_registry_rejects_duplicate_and_unknown_tools():
    registry = ToolRegistry([BashTool()])
    with pytest.raises(ValueError, match="already registered"):
        registry.register(BashTool())
    with pytest.raises(UnknownToolError, match="Available tools: bash"):
        registry.get("missing")


def test_bash_schema_is_the_validation_source():
    registry = ToolRegistry([BashTool()])
    parameters = registry.specs()[0]["function"]["parameters"]
    assert parameters["required"] == ["command"]
    assert parameters["additionalProperties"] is False
    with pytest.raises(ToolArgumentError, match="command: Field required"):
        registry.execute(ToolCall("call-1", "bash", {}), ToolContext(RecordingEnvironment()))
    with pytest.raises(ToolArgumentError, match="Extra inputs are not permitted"):
        registry.execute(
            ToolCall("call-2", "bash", {"command": "pwd", "unexpected": True}),
            ToolContext(RecordingEnvironment()),
        )


def test_bash_delegates_to_environment_and_preserves_results():
    env = RecordingEnvironment(
        [
            {"output": "done\n", "returncode": 0, "exception_info": "", "extra": {"duration": 0.1}},
            {"output": "failed\n", "returncode": 7, "exception_info": ""},
        ]
    )
    registry = ToolRegistry([BashTool(timeout=12)])
    success = registry.execute(ToolCall("one", "bash", {"command": "pwd"}), ToolContext(env, "/workspace"))
    failure = registry.execute(ToolCall("two", "bash", {"command": "false"}), ToolContext(env, "/workspace"))
    assert env.calls == [({"command": "pwd"}, "/workspace", 12), ({"command": "false"}, "/workspace", 12)]
    assert success.success and success.output == "done\n" and success.metadata == {"duration": 0.1}
    assert not failure.success and failure.returncode == 7 and failure.output == "failed\n"


def test_registry_does_not_swallow_control_flow_or_tool_bugs():
    class SubmittingEnvironment(RecordingEnvironment):
        def execute(self, action: dict, cwd: str = "", *, timeout: int | None = None) -> dict[str, Any]:
            raise Submitted({"role": "exit", "content": "done", "extra": {"exit_status": "Submitted"}})

    with pytest.raises(Submitted):
        ToolRegistry([BashTool()]).execute(
            ToolCall("submit", "bash", {"command": "finish"}), ToolContext(SubmittingEnvironment())
        )
    with pytest.raises(RuntimeError, match="tool bug"):
        ToolRegistry([BrokenTool()]).execute(ToolCall("broken", "broken", {}), ToolContext(RecordingEnvironment()))


def test_get_tools_supports_defaults_short_names_and_class_paths():
    assert get_tools().names == [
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
    ]
    assert get_tools([{"type": "bash", "timeout": 9}]).get("bash").config.timeout == 9
    assert get_tools([{"type": "litecode_agent.tools.bash.BashTool"}]).names == ["bash"]
    assert get_tool_class("bash") is BashTool
    with pytest.raises(ValueError, match="Unknown tool type"):
        get_tools([{"type": "not_a_tool"}])
