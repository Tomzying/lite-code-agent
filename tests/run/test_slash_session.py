import json
import os
import subprocess
import sys
from io import StringIO

from rich.console import Console

from litecode_agent.agents.interactive import InteractiveAgent
from litecode_agent.environments.local import LocalEnvironment
from litecode_agent.models.test_models import DeterministicModel, make_output
from litecode_agent.run.litecode import main
from litecode_agent.session import load_session
from litecode_agent.terminal.screen import screen_prompt


def test_internal_resume_context_stays_in_history_but_not_display(tmp_path):
    agent = InteractiveAgent(
        DeterministicModel(outputs=[]),
        LocalEnvironment(cwd=str(tmp_path)),
        system_template="system",
        instance_template="{{task}}",
    )
    output = StringIO()
    agent.ui.console = Console(file=output, width=200)
    agent.n_calls = 1
    messages = [
        {
            "role": "user",
            "content": "<resume_event>Previous run ended with Answered.</resume_event>\n\n"
            "Continue with this additional task:\n\n旧会话的新任务",
            "extra": {"resume": True},
        },
        {
            "role": "user",
            "content": "internal recovery state",
            "extra": {"resume": True, "user_task": "新的任务"},
        },
        {"role": "user", "content": "hidden memory", "extra": {"memory_context": True}},
        {"role": "user", "content": "hidden budget", "extra": {"runtime_budget": {"remaining_calls": 2}}},
        {
            "role": "user",
            "content": "<resume_event>interrupted</resume_event>\n\nContinue the interrupted task.",
            "extra": {"resume": True},
        },
        {"role": "user", "content": "Explain <resume_event> literally"},
    ]
    agent.add_messages(*messages)
    live = output.getvalue()
    output.seek(0)
    output.truncate()
    agent.replay_history(messages)
    for rendered in (live, output.getvalue()):
        assert "旧会话的新任务" in rendered and "新的任务" in rendered
        assert "Explain <resume_event> literally" in rendered
        assert "Previous run" not in rendered and "Continue" not in rendered
        assert "internal recovery" not in rendered and "hidden" not in rendered
    assert agent.messages == messages


def test_name_saves_without_model_call_and_survives_restore(tmp_path):
    path = tmp_path / "named.traj.json"
    model = DeterministicModel(outputs=[])
    agent = InteractiveAgent(
        model,
        LocalEnvironment(cwd=str(tmp_path)),
        output_path=path,
        system_template="system",
        instance_template="{{task}}",
    )
    agent.messages = [{"role": "user", "content": "original task"}]
    assert agent.handle_command("/name  修复登录\n 问题 ") == ""
    assert load_session(path).title == "修复登录 问题"
    assert agent.handle_command("/name") == ""
    agent.generate_session_title("another task")
    assert model.current_index == -1 and agent.n_calls == 0
    restored = InteractiveAgent(
        model,
        LocalEnvironment(cwd=str(tmp_path)),
        output_path=path,
        system_template="system",
        instance_template="{{task}}",
    )
    restored.restore_session(load_session(path).data)
    assert restored.session_info == {"title": "修复登录 问题", "title_source": "user"}
    assert restored.messages == agent.messages
    assert restored.handle_command("/name 新名称") == ""
    assert load_session(path).title == "新名称"


def test_cli_switch_saves_original_and_resumes_completed_session(tmp_path):
    saved = tmp_path / "saved.traj.json"
    old = InteractiveAgent(
        DeterministicModel(outputs=[make_output("previous result", [])]),
        LocalEnvironment(cwd=str(tmp_path)),
        system_template="system",
        instance_template="{{task}}",
        output_path=saved,
        confirm_exit=False,
    )
    assert old.run("previous task")["task_status"] == "completed"
    current = tmp_path / "current.traj.json"
    config = tmp_path / "config.yaml"
    config.write_text(
        json.dumps(
            {
                "agent": {"system_template": "system", "instance_template": "{{task}}"},
                "model": {
                    "model_class": "deterministic",
                    "model_name": "offline",
                    "outputs": [make_output("new result", [])],
                },
                "environment": {"environment_class": "local", "cwd": str(tmp_path)},
            }
        )
    )
    inputs = iter(["/resume " + str(saved), "/name renamed after resume", "continue previous task", ""])
    token = screen_prompt.set(lambda *args, **kwargs: next(inputs))
    try:
        resumed = main(
            config_spec=[str(config)],
            output=current,
            task="current task",
            no_tui=True,
            unsafe_local=True,
            model_name=None,
            model_class=None,
            agent_class=None,
            environment_class=None,
            cost_limit=None,
            display=None,
            resume=None,
            key_test=False,
            exit_immediately=False,
        )
    finally:
        screen_prompt.reset(token)
    assert load_session(current).data["info"]["exit_status"] == "SessionSwitched"
    assert resumed.config.output_path == saved.resolve()
    restored = load_session(saved)
    assert restored.title == "renamed after resume"
    assert restored.is_completed and restored.data["info"]["model_stats"]["api_calls"] == 2
    assert any(m.get("content") == "previous task" for m in restored.messages)
    assert any(m.get("extra", {}).get("resume") for m in restored.messages)


def test_llm_session_title_is_saved_once_separately_from_history(tmp_path):
    class NamedModel(DeterministicModel):
        def query_summary(self, messages, **kwargs):
            self.title_requests = getattr(self, "title_requests", []) + [(messages, kwargs)]
            return make_output("修复登录逻辑", [], cost=0.01)

    path = tmp_path / "session.traj.json"
    model = NamedModel(outputs=[make_output("fixed", [], cost=0.1), make_output("checked", [], cost=0.1)])
    agent = InteractiveAgent(
        model,
        LocalEnvironment(cwd=str(tmp_path)),
        generate_title=True,
        system_template="system",
        instance_template="{{task}}\n<system_information>internal platform</system_information>",
        confirm_exit=False,
        output_path=path,
    )
    output = StringIO()
    agent.ui.console = Console(file=output, width=200)
    assert agent.run("Fix the login logic")["task_status"] == "completed"
    saved = load_session(path)
    assert saved.title == "修复登录逻辑" and saved.data["session"]["title_source"] == "llm"
    assert len(model.title_requests) == 1 and len(model.title_requests[0][1]["tools"]) == 0
    assert not any(m.get("content") == "修复登录逻辑" for m in saved.messages)
    assert "<system_information>" in saved.messages[1]["content"]
    assert "<system_information>" not in output.getvalue()
    output.seek(0)
    output.truncate()
    agent.replay_history(saved.messages)
    assert "Fix the login logic" in output.getvalue() and "<system_information>" not in output.getvalue()
    assert agent.run("Check the fix")["task_status"] == "completed"
    assert len(model.title_requests) == 1 and agent.n_calls == 3
    assert agent.cost == 0.21000000000000002


def test_clear_then_resume_by_name_replaces_context_and_preserves_files(tmp_path):
    config = tmp_path / "config.yaml"
    config.write_text(
        json.dumps(
            {
                "agent": {"system_template": "system", "instance_template": "{{task}}"},
                "model": {
                    "model_class": "deterministic",
                    "model_name": "offline",
                    "outputs": [make_output("result", [], cost=0)],
                },
                "environment": {"environment_class": "local", "cwd": str(tmp_path)},
            }
        )
    )
    script = """
import sys
from pathlib import Path
from litecode_agent.run.litecode import main
from litecode_agent.session import load_session
from litecode_agent.terminal.screen import screen_prompt
inputs = iter(['/clear', 'fresh task', '/resume', '', '/resume old task', 'return to old', ''])
token = screen_prompt.set(lambda *args, **kwargs: next(inputs))
try:
    agent = main(config_spec=[sys.argv[1]], output=Path(sys.argv[2]), task='old task',
                 no_tui=True, unsafe_local=True, model_name=None, model_class=None,
                 agent_class=None, environment_class=None, cost_limit=None,
                 display=None, resume=None,
                 key_test=False, exit_immediately=False)
finally:
    screen_prompt.reset(token)
assert agent.config.output_path == Path(sys.argv[2])
assert any(m.get('content') == 'old task' for m in agent.messages)
assert not any('fresh task' in str(m.get('content','')) for m in agent.messages)
paths = [p for p in (Path(sys.argv[3])/'sessions').glob('*.traj.json') if p != Path(sys.argv[2])]
assert len(paths) == 1
fresh = load_session(paths[0])
assert any(m.get('content') == 'fresh task' for m in fresh.messages)
assert not any('old task' in str(m.get('content','')) for m in fresh.messages)
assert load_session(sys.argv[2]).is_completed
"""
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            script,
            str(config),
            str(tmp_path / "global/sessions/old.traj.json"),
            str(tmp_path / "global"),
        ],
        env=os.environ | {"LITECODE_GLOBAL_CONFIG_DIR": str(tmp_path / "global"), "LITECODE_CONFIGURED": "1"},
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "Session selection cancelled" in result.stdout
    assert "If the task is complete, empty Enter exits." in result.stdout
    summary = result.stdout.rsplit("Session ended", 1)[1]
    assert "old task" in summary and "offline" in summary
    assert "Elapsed" in summary and "Session cost" in summary and "Model calls" in summary
    assert "old.traj.json" in summary


def test_fallback_model_preserves_tools_and_additive_explorer():
    from litecode_agent.config import get_config_from_spec
    from litecode_agent.run.litecode import resolve_config

    base, gpt, explore = [get_config_from_spec(name) for name in ("litecode.yaml", "chatgpt.yaml", "subagent.yaml")]
    for tools in ([], [{"type": "read_file"}]):
        config = resolve_config([base, explore, {"tools": tools}])
        assert config["tools"] == tools and config["model"]["auth"]["type"] == "chatgpt"
    assert resolve_config([base, gpt, explore])["tools"] == gpt["tools"] + [
        {"type": "explore_codebase", "max_workers": 3, "step_limit": 5, "timeout": 90}
    ]
    assert resolve_config([base, explore])["tools"][-1]["type"] == "explore_codebase"


def test_inline_secrets_do_not_reach_saved_config(tmp_path):
    from litecode_agent.models.litellm_model import LitellmModel

    model = LitellmModel(
        model_name="openai/test",
        model_kwargs={"api_key": "private-canary", "extra_headers": {"X-Service-Key": "private-canary"}},
        api_key_env="SERVICE_API_KEY",
    )
    agent = InteractiveAgent(
        model,
        LocalEnvironment(env={"CUSTOM_TOKEN": "private-canary", "LANG": "C"}),
        system_template="sys",
        instance_template="{{task}}",
        model_options={"alt": {"model_kwargs": {"api_key": "private-canary"}}},
    )
    path = tmp_path / "saved.json"
    agent.save(path)
    assert "private-canary" not in path.read_text() + json.dumps(model.serialize())
    assert model.config.model_kwargs["api_key"] == "private-canary"
    config = json.loads(path.read_text())["info"]["config"]
    assert config["model"]["api_key_env"] == "SERVICE_API_KEY" and config["environment"]["env"] == {"LANG": "C"}
