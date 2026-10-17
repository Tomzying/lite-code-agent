import json
import os
import subprocess
import sys
from io import StringIO
from pathlib import Path
from typing import Any

import pytest
from rich.console import Console

from litecode_agent.agents.default import DefaultAgent
from litecode_agent.agents.interactive import InteractiveAgent
from litecode_agent.environments.local import LocalEnvironment
from litecode_agent.exceptions import FormatError
from litecode_agent.models.test_models import DeterministicToolcallModel, make_toolcall_output
from litecode_agent.models.utils.actions_toolcall import chat_tool_specs
from litecode_agent.terminal import TerminalUI
from litecode_agent.tools import ToolArgumentError, ToolCall, ToolContext, ToolRegistry, get_tools
from litecode_agent.tools.bash import BashTool


class RecordingEnvironment:
    def __init__(self, outputs: list[dict] | None = None):
        self.config = {}
        self.calls: list[dict] = []
        self.outputs = outputs or [{"output": "ok\n", "returncode": 0, "exception_info": ""}]

    def execute(self, action: dict, cwd: str = "", *, timeout: int | None = None) -> dict[str, Any]:
        self.calls.append(action)
        return self.outputs[len(self.calls) - 1]

    def get_template_vars(self, **kwargs) -> dict[str, Any]:
        return kwargs

    def serialize(self) -> dict:
        return {}


class RecordingModel(DeterministicToolcallModel):
    received_tools = None

    def query(self, messages: list[dict[str, str]], **kwargs) -> dict:
        self.received_tools = kwargs.get("tools")
        return super().query(messages, **kwargs)


class FormatTemplateModel(DeterministicToolcallModel):
    def get_template_vars(self, **kwargs) -> dict[str, Any]:
        return {**super().get_template_vars(**kwargs), "format_error_template": "Tool error: {{ error }}"}


def agent_config(**kwargs) -> dict:
    return {
        "system_template": "system",
        "instance_template": "{{ task }}",
        "cost_limit": 0,
        **kwargs,
    }


def tool_message(*actions: dict) -> dict:
    return make_toolcall_output(
        None,
        [
            {
                "id": action["tool_call_id"],
                "type": "function",
                "function": {"name": action["name"], "arguments": "{}"},
            }
            for action in actions
        ],
        list(actions),
    )


def test_direct_answer_finishes_without_touching_environment():
    env = RecordingEnvironment()
    agent = DefaultAgent(
        DeterministicToolcallModel(outputs=[make_toolcall_output("你好，我是 LiteCode。", [], [])]),
        env,
        **agent_config(output_path=None),
    )
    result = agent.run("你好，你叫什么？")
    assert result["exit_status"] == "Answered"
    assert result["task_status"] == "completed"
    assert result["submission"] == "你好，我是 LiteCode。"
    assert env.calls == []
    assert agent.messages[-2]["role"] == "assistant"


def test_follow_up_keeps_history_but_resets_task_memory():
    env = RecordingEnvironment()
    agent = DefaultAgent(
        DeterministicToolcallModel(
            outputs=[
                make_toolcall_output("First answer", [], []),
                make_toolcall_output("Follow-up answer", [], []),
            ]
        ),
        env,
        **agent_config(output_path=None),
    )
    agent.run("First question")
    agent.memory.update({"plan": ["Old task plan"]})
    trajectory = agent.serialize()
    assert agent.resume(trajectory, task="Follow-up question")["submission"] == "Follow-up answer"
    assert agent.memory.state.goal == "Follow-up question"
    assert agent.memory.state.plan == []
    assert "First answer" in str(agent.messages)
    assert env.calls == []


def test_interactive_direct_answer_is_displayed_once():
    output = StringIO()
    agent = InteractiveAgent(
        DeterministicToolcallModel(outputs=[make_toolcall_output("你好，我是 LiteCode。", [], [])]),
        RecordingEnvironment(),
        **agent_config(output_path=None, mode="auto", confirm_exit=False),
    )
    agent.ui = TerminalUI("default", Console(file=output, color_system=None, width=100))
    assert agent.run("你叫什么？")["exit_status"] == "Answered"
    assert output.getvalue().count("你好，我是 LiteCode。") == 1


@pytest.mark.parametrize(
    ("action", "error"),
    [
        ({"tool_call_id": "unknown", "name": "missing", "arguments": {}}, "Unknown tool"),
        ({"tool_call_id": "missing-arg", "name": "bash", "arguments": {}}, "Field required"),
        (
            {"tool_call_id": "extra-arg", "name": "bash", "arguments": {"command": "pwd", "extra": 1}},
            "Extra inputs are not permitted",
        ),
    ],
)
def test_protocol_errors_are_observed_without_executing(action: dict, error: str):
    env = RecordingEnvironment()
    agent = DefaultAgent(
        DeterministicToolcallModel(outputs=[]), env, tools=ToolRegistry([BashTool()]), **agent_config()
    )
    with pytest.raises(FormatError) as exc:
        agent.execute_actions(tool_message(action))
    assert error in exc.value.messages[0]["content"]
    assert env.calls == []
    assert agent.messages[0]["role"] == "tool"
    assert agent.messages[0]["tool_call_id"] == action["tool_call_id"]


def test_protocol_error_uses_model_format_error_template():
    agent = DefaultAgent(
        FormatTemplateModel(outputs=[]),
        RecordingEnvironment(),
        tools=ToolRegistry([BashTool()]),
        **agent_config(),
    )
    with pytest.raises(FormatError) as exc:
        agent.execute_actions(tool_message({"tool_call_id": "bad", "name": "missing", "arguments": {}}))
    assert exc.value.messages[0]["content"].startswith("Tool error: Unknown tool 'missing'")


def test_apply_patch_nul_is_recoverable_tool_argument_error(tmp_path: Path):
    (tmp_path / "sample.txt").write_text("old\n")
    invalid = "*** Begin Patch\n*** Update File: sample.txt\n@@\n-old\x00\n+new\n*** End Patch"
    valid = "*** Begin Patch\n*** Update File: sample.txt\n@@\n-old\n+new\n*** End Patch"
    tools = get_tools([{"type": "apply_patch"}])
    environment = LocalEnvironment(cwd=str(tmp_path), env={"PATH": f"{Path(sys.executable).parent}:{os.environ['PATH']}"})
    with pytest.raises(ToolArgumentError, match="NUL characters"):
        tools.execute(ToolCall("invalid", "apply_patch", {"patch": invalid}), ToolContext(environment))
    assert (tmp_path / "sample.txt").read_text() == "old\n"
    agent = DefaultAgent(
        DeterministicToolcallModel(
            outputs=[
                tool_message({"tool_call_id": "invalid", "name": "apply_patch", "arguments": {"patch": invalid}}),
                tool_message({"tool_call_id": "valid", "name": "apply_patch", "arguments": {"patch": valid}}),
                make_toolcall_output("Done", [], []),
            ]
        ),
        environment,
        tools=tools,
        **agent_config(output_path=None),
    )
    assert agent.run("Replace old with new")["exit_status"] == "Answered"
    assert (tmp_path / "sample.txt").read_text() == "new\n"
    observations = [message for message in agent.messages if message.get("role") == "tool"]
    assert [message["tool_call_id"] for message in observations] == ["invalid", "valid"]
    assert "NUL characters" in observations[0]["content"] and "Success." in observations[1]["content"]


def test_model_receives_registry_and_tool_call_ids_are_preserved():
    actions = [
        {"tool_call_id": "first", "name": "bash", "arguments": {"command": "one"}},
        {"tool_call_id": "second", "name": "bash", "arguments": {"command": "two"}},
    ]
    model = RecordingModel(outputs=[tool_message(*actions)])
    env = RecordingEnvironment(
        [
            {"output": "one\n", "returncode": 0, "exception_info": ""},
            {"output": "two\n", "returncode": 0, "exception_info": ""},
        ]
    )
    registry = ToolRegistry([BashTool()])
    agent = DefaultAgent(model, env, tools=registry, **agent_config())
    agent.add_messages({"role": "system", "content": "system"}, {"role": "user", "content": "task"})
    observations = agent.step()
    assert model.received_tools is registry
    assert chat_tool_specs(model.received_tools) == registry.specs()
    assert [message["tool_call_id"] for message in observations] == ["first", "second"]
    assert env.calls == [{"command": "one"}, {"command": "two"}]


def test_repeated_unknown_tools_stop_after_configured_limit():
    outputs = [tool_message({"tool_call_id": str(i), "name": "missing", "arguments": {}}) for i in range(3)]
    env = RecordingEnvironment()
    agent = DefaultAgent(
        DeterministicToolcallModel(outputs=outputs),
        env,
        tools=ToolRegistry([BashTool()]),
        **agent_config(max_consecutive_format_errors=3),
    )
    assert agent.run("task")["exit_status"] == "RepeatedFormatError"
    assert agent.n_calls == 3
    assert env.calls == []
    assert len([message for message in agent.messages if message.get("role") == "tool"]) == 3


def test_agent_runs_specialized_tool_workflow(tmp_path: Path):
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    (tmp_path / "maths.py").write_text("def total(a, b):\n    return a - b\n")
    (tmp_path / "test_maths.py").write_text(
        "from maths import total\n\ndef test_total():\n    assert total(2, 3) == 5\n"
    )
    subprocess.run(["git", "add", "."], cwd=tmp_path, check=True)
    subprocess.run(
        ["git", "-c", "user.name=Test", "-c", "user.email=test@example.com", "commit", "-qm", "initial"],
        cwd=tmp_path,
        check=True,
    )
    patch = """*** Begin Patch
*** Update File: maths.py
@@
 def total(a, b):
-    return a - b
+    return a + b
*** End Patch
"""
    actions = [
        ("search", "search_code", {"query": "def total", "path": "."}),
        ("read", "read_file", {"path": "maths.py", "start_line": 1, "end_line": 2}),
        ("patch", "apply_patch", {"patch": patch}),
        ("test", "run_test", {"runner": "pytest", "path": "test_maths.py"}),
        ("diff", "git_diff", {}),
    ]
    outputs = []
    for call_id, name, arguments in actions:
        action = {"tool_call_id": call_id, "name": name, "arguments": arguments}
        outputs.append(
            make_toolcall_output(
                None,
                [
                    {
                        "id": call_id,
                        "type": "function",
                        "function": {"name": name, "arguments": json.dumps(arguments)},
                    }
                ],
                [action],
            )
        )
    outputs.append(make_toolcall_output("Fixed total calculation. pytest test_maths.py: 1 passed", [], []))
    env = LocalEnvironment(
        cwd=str(tmp_path),
        env={"PATH": f"{Path(sys.executable).parent}:{os.environ['PATH']}"},
    )
    agent = DefaultAgent(DeterministicToolcallModel(outputs=outputs), env, tools=get_tools(), **agent_config())
    info = agent.run("Fix total")
    assert info["exit_status"] == "Answered" and info["task_status"] == "completed"
    assert "1 passed" in info["submission"] and info["verification_status"] == "unverified"
    observations = [message for message in agent.messages if message.get("role") == "tool"]
    assert [message["tool_call_id"] for message in observations] == [
        "search",
        "read",
        "patch",
        "test",
        "diff",
    ]
    assert all("<tool_metadata>" in message["content"] for message in observations)
    assert "1 passed" in observations[3]["content"] and "return a + b" in (tmp_path / "maths.py").read_text()
    memory = agent.serialize()["memory"]
    assert memory["goal"] == "Fix total" and memory["changes"] == ["Modified maths.py"]
    assert memory["tests"] == ["test_maths.py: 1 passed"]
