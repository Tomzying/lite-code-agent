import json
from pathlib import Path

import pytest
import yaml

from litecode_agent.agents.interactive import InteractiveAgent
from litecode_agent.environments.local import LocalEnvironment
from litecode_agent.models.test_models import DeterministicToolcallModel, make_toolcall_output
from litecode_agent.session import SessionError, load_session


def response(name: str, arguments: dict, call_id: str) -> dict:
    action = {"tool_call_id": call_id, "name": name, "arguments": arguments}
    return make_toolcall_output(
        name,
        [{"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}],
        [action],
    )


def agent_config() -> dict:
    config = yaml.safe_load(Path("src/litecode_agent/config/litecode.yaml").read_text())["agent"]
    return config | {"display_mode": "quiet", "confirm_exit": False, "output_path": None}


@pytest.mark.parametrize(("tool_configs",), [(None,), ([{"type": "bash"}, {"type": "litecode_agent.tools.submit.SubmitTool"}],)])  # noqa: PT006
def test_load_session_validates_and_reconstructs_runtime_config(tmp_path, tool_configs):
    path = tmp_path / "run.traj.json"
    path.write_text(
        json.dumps(
            {
                "trajectory_format": "lite-code-agent-1",
                "messages": [{"role": "exit", "extra": {"exit_status": "LimitsExceeded"}}],
                "tool_configs": tool_configs,
                "info": {
                    "config": {
                        "agent": {"system_template": "system"},
                        "agent_type": "pkg.Agent",
                        "model": {"model_name": "provider/model"},
                        "model_type": "pkg.Model",
                        "environment": {"cwd": "/work"},
                        "environment_type": "pkg.Environment",
                        "tools": ["bash", "submit"],
                    }
                },
            }
        )
    )

    session = load_session(path)
    config = session.runtime_config()

    assert session.path == path.resolve() and not session.is_completed
    assert config["agent"]["agent_class"] == "pkg.Agent"
    assert config["model"] == {"model_name": "provider/model", "model_class": "pkg.Model"}
    assert config["environment"]["environment_class"] == "pkg.Environment"
    assert config["tools"] == [{"type": "bash"}]
    session.data["tool_configs"] = []
    assert session.runtime_config()["tools"] == []


@pytest.mark.parametrize("data", [{}, {"trajectory_format": "lite-code-agent-1", "messages": []}])
def test_load_session_rejects_invalid_trajectories(tmp_path, data):
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(data))

    with pytest.raises(SessionError):
        load_session(path)


def test_agent_resume_restores_history_memory_and_usage():
    first = InteractiveAgent(
        DeterministicToolcallModel(outputs=[response("bash", {"command": "echo inspected"}, "bash-1")]),
        LocalEnvironment(),
        **(agent_config() | {"step_limit": 1}),
    )
    assert first.run("Find and fix the bug")["exit_status"] == "LimitsExceeded"
    trajectory = first.serialize()

    resumed = InteractiveAgent(
        DeterministicToolcallModel(
            outputs=[
                make_toolcall_output("fixed", [], [])
            ]
        ),
        LocalEnvironment(),
        **(agent_config() | {"step_limit": 3}),
    )
    result = resumed.resume(trajectory)

    assert result["task_status"] == "completed" and result["submission"] == "fixed"
    assert resumed.n_calls == 2 and resumed.cost == 2
    assert resumed.memory.state.goal == "Find and fix the bug"
    assert any(message.get("extra", {}).get("resume") for message in resumed.messages)
    assert any("inspected" in str(message.get("content", "")) for message in resumed.messages)


def test_completed_session_requires_an_additional_task():
    agent = InteractiveAgent(
        DeterministicToolcallModel(outputs=[]),
        LocalEnvironment(),
        **agent_config(),
    )
    with pytest.raises(ValueError, match="provide a new task"):
        agent.resume(
            {
                "messages": [
                    {"role": "system", "content": "system"},
                    {"role": "exit", "content": "done", "extra": {"exit_status": "Submitted"}},
                ]
            }
        )


def test_restore_replaces_active_context_without_model_request():
    model = DeterministicToolcallModel(outputs=[])
    agent = InteractiveAgent(model, LocalEnvironment(), **agent_config())
    agent.messages = [{"role": "user", "content": "unrelated active conversation"}]
    agent.memory.reset("unrelated goal")
    agent.memory.update({"add_findings": ["unrelated finding"]})
    target = {
        "messages": [
            {"role": "user", "content": "target task"},
            {"role": "exit", "content": "target result", "extra": {"exit_status": "Submitted"}},
        ],
        "info": {"model_stats": {"api_calls": 4, "instance_cost": 0.25}},
        "memory": {"goal": "target task", "findings": ["target finding"]},
        "context_stats": {"estimated_tokens": 1234},
    }
    agent.restore_session(target)
    assert agent.messages == target["messages"] and agent.messages is not target["messages"]
    assert agent.n_calls == 4 and agent.cost == 0.25 and model.current_index == -1
    assert agent.memory.state.goal == "target task" and agent.last_request_tokens == 1234
    assert "target finding" in agent.memory.render() and "unrelated" not in agent.memory.render()
    agent.messages[0]["content"] = "changed"
    assert target["messages"][0]["content"] == "target task"
