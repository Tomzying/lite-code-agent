import json
import subprocess

from litecode_agent.agents.default import DefaultAgent
from litecode_agent.config import get_config_from_spec
from litecode_agent.environments.local import LocalEnvironment
from litecode_agent.models.test_models import DeterministicToolcallModel, make_toolcall_output
from litecode_agent.run.benchmarks.swebench import DATASET_MAPPING, prediction_from_run
from litecode_agent.tools import get_tools
from litecode_agent.utils.serialize import recursive_merge


def test_benchmark_config_uses_final_answer_and_workspace_patch():
    config = recursive_merge(get_config_from_spec("swebench.yaml"), get_config_from_spec("swebench_litecode.yaml"))
    assert config["run"]["patch_from_workspace"] is True
    assert "submit" not in get_tools(config["tools"]).names
    assert "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT" not in config["agent"]["instance_template"]
    assert config["agent"]["memory"]["enabled"] is True
    assert DATASET_MAPPING["verified"] == "princeton-nlp/SWE-bench_Verified"


def test_prediction_collects_only_tracked_source_changes(tmp_path):
    (tmp_path / "src").mkdir()
    (tmp_path / "tests").mkdir()
    (tmp_path / "src" / "feature.py").write_text("value = 1\n")
    (tmp_path / "tests" / "test_feature.py").write_text("assert True\n")
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    subprocess.run(["git", "add", "."], cwd=tmp_path, check=True)
    subprocess.run(
        ["git", "-c", "user.name=Test", "-c", "user.email=test@example.com", "commit", "-qm", "baseline"],
        cwd=tmp_path,
        check=True,
    )
    (tmp_path / "src" / "feature.py").write_text("value = 2\n")
    (tmp_path / "tests" / "test_feature.py").write_text("assert False\n")
    (tmp_path / "src" / "new.py").write_text("not included\n")
    subprocess.run(["git", "add", "src/feature.py"], cwd=tmp_path, check=True)

    env = LocalEnvironment(cwd=str(tmp_path))
    patch = prediction_from_run(
        {"task_status": "completed", "submission": "summary"}, env, {"run": {"patch_from_workspace": True}}
    )
    assert "src/feature.py" in patch
    assert "tests/test_feature.py" not in patch
    assert "src/new.py" not in patch
    assert "summary" not in patch
    assert (
        subprocess.run(["git", "apply", "--reverse", "--check"], input=patch, text=True, cwd=tmp_path).returncode == 0
    )
    assert (
        prediction_from_run(
            {"task_status": "blocked", "submission": "partial"}, env, {"run": {"patch_from_workspace": True}}
        )
        == ""
    )
    assert prediction_from_run({"submission": "legacy patch"}, env, {}) == "legacy patch"


def test_agent_final_answer_produces_evaluable_patch(tmp_path):
    (tmp_path / "feature.py").write_text("value = 1\n")
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    subprocess.run(["git", "add", "."], cwd=tmp_path, check=True)
    subprocess.run(
        ["git", "-c", "user.name=Test", "-c", "user.email=test@example.com", "commit", "-qm", "baseline"],
        cwd=tmp_path,
        check=True,
    )
    patch = "*** Begin Patch\n*** Update File: feature.py\n@@\n-value = 1\n+value = 2\n*** End Patch\n"
    outputs = [
        make_toolcall_output(
            "Fix the value",
            [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "apply_patch", "arguments": json.dumps({"patch": patch})},
                }
            ],
            [{"tool_call_id": "call_1", "name": "apply_patch", "arguments": {"patch": patch}}],
        ),
        make_toolcall_output("Fixed value", [], []),
    ]
    config = recursive_merge(get_config_from_spec("swebench.yaml"), get_config_from_spec("swebench_litecode.yaml"))
    env = LocalEnvironment(cwd=str(tmp_path))
    agent = DefaultAgent(
        DeterministicToolcallModel(outputs=outputs),
        env,
        tools=get_tools(config["tools"]),
        system_template=config["agent"]["system_template"],
        instance_template=config["agent"]["instance_template"],
        cost_limit=0,
    )
    result = agent.run("Fix the value")
    prediction = prediction_from_run(result, env, config)
    assert result["task_status"] == "completed"
    assert result["submission"] != prediction
    assert "value = 2" in prediction
    assert (
        subprocess.run(["git", "apply", "--reverse", "--check"], input=prediction, text=True, cwd=tmp_path).returncode
        == 0
    )
