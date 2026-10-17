import json
import subprocess
import sys

import pytest
from typer import BadParameter
from typer.testing import CliRunner

from litecode_agent.run.benchmarks.exercism_data import inventory, load_dataset, write_json
from litecode_agent.run.benchmarks.multiharness import (
    Harness,
    RunConfig,
    app,
    cli_config,
    evaluate,
    grade,
    pi_usage,
    select_tasks,
    summarize,
)


@pytest.mark.parametrize(("kwargs", "message"), [
    (["max_tokens={}"], "positive integers"),
    (["max_tokens=0"], "positive integers"),
    (["max_tokens=true"], "positive integers"),
    (["max_tokens=1.5"], "positive integers"),
    (["max_tokens=1000", "max_output_tokens=2000"], "Conflicting"),
])
def test_cli_output_limit_errors_are_configuration_errors(kwargs, message):
    with pytest.raises(BadParameter, match=message):
        cli_config(None, {}, ["litecode"], None, None, None, None, kwargs, [])


@pytest.fixture
def dataset(tmp_path):
    root = tmp_path / "dataset"
    task = root / "exercises/practice/leap"
    (task / ".meta").mkdir(parents=True)
    (task / ".docs").mkdir()
    (task / ".docs/instructions.md").write_text("Implement leap_year(year).")
    (task / "leap.py").write_text("def leap_year(year):\n    raise NotImplementedError\n")
    (task / "leap_test.py").write_text(
        "import unittest\nfrom leap import leap_year\n"
        "class TestLeap(unittest.TestCase):\n"
        "    def test_leap(self):\n        self.assertTrue(leap_year(2000))\n"
        "    @unittest.skip('Remove this decorator')\n"
        "    def test_common(self):\n        self.assertFalse(leap_year(1900))\n"
    )
    write_json(task / ".meta/config.json", {"files": {"solution": ["leap.py"], "test": ["leap_test.py"]}})
    write_json(root / "manifest.json", inventory(root))
    return root


@pytest.mark.parametrize(("details", "reasoning", "cached"), [
    ({"completion_tokens_details": None, "prompt_tokens_details": None}, None, None),
    ({"completion_tokens_details": None, "output_tokens_details": {"reasoning_tokens": 7},
      "prompt_tokens_details": None, "input_tokens_details": {"cached_tokens": 9}}, 7, 9),
])
def test_usage_accepts_nullable_provider_details(details, reasoning, cached):
    from litecode_agent.run.benchmarks.harness_worker import litecode_usage

    usage = litecode_usage({
        "info": {"model_stats": {"api_calls": 1, "instance_cost": 0.01}},
        "messages": [{"extra": {"response": {"usage": {
            "prompt_tokens": 30, "completion_tokens": 10, **details,
        }}}}],
    })
    assert usage["usage_complete"] and usage["input_tokens"] == 30 and usage["output_tokens"] == 10
    assert usage["reasoning_tokens"] == reasoning and usage["cache_read_tokens"] == cached


def test_responses_usage_is_counted_from_top_level_response():
    from litecode_agent.run.benchmarks.harness_worker import litecode_usage

    usage = litecode_usage({
        "info": {"model_stats": {"api_calls": 1, "instance_cost": 0.01}},
        "messages": [{"object": "response", "usage": {
            "input_tokens": 120, "output_tokens": 30,
            "input_tokens_details": {"cached_tokens": 40}, "output_tokens_details": {"reasoning_tokens": 10},
        }}],
    })
    assert usage["usage_complete"] and usage["usage_requests"] == 1
    assert usage["input_tokens"] == 120 and usage["output_tokens"] == 30
    assert usage["cache_read_tokens"] == 40 and usage["reasoning_tokens"] == 10


def test_dataset_integrity_and_dry_run_without_model_calls(dataset, tmp_path):
    config = tmp_path / "run.yaml"
    config.write_text(
        f"dataset: {dataset}\noutput: {tmp_path / 'output'}\nharnesses:\n"
        f"  - name: deterministic\n    kind: command\n    argv: [{sys.executable}, --version]\n"
    )
    result = CliRunner().invoke(app, ["run", "--config", str(config), "--dry-run"])
    assert result.exit_code == 0 and "1 tasks × 1 harnesses" in result.stdout
    assert not list((tmp_path / "output").glob("*/*/result.json"))
    (dataset / "exercises/practice/leap/leap.py").write_text("changed")
    with pytest.raises(ValueError, match="Dataset modified"):
        load_dataset(dataset)


def test_pi_usage_does_not_double_count_stream_events_and_unknown_is_null():
    message = {
        "role": "assistant",
        "usage": {
            "input": 100,
            "output": 20,
            "reasoning": 8,
            "cacheRead": 50,
            "cacheWrite": 0,
            "cost": {"total": 0.01},
        },
    }
    events = [
        {"type": "message_end", "message": message},
        {"type": "agent_end", "messages": [message]},
        {"type": "message_update", "message": message},
    ]
    usage = pi_usage("\n".join(json.dumps(event) for event in events))
    assert usage["input_tokens"] == 150 and usage["output_tokens"] == 20 and usage["reasoning_tokens"] == 8
    assert usage["cost_usd"] == 0.01 and usage["model_calls"] == 1
    assert pi_usage("no usage")["cost_usd"] is None


@pytest.mark.skipif(sys.platform != "darwin", reason="Seatbelt backend")
def test_hidden_tests_unskipped_external_repair_resume_and_summary(dataset, tmp_path):
    script = tmp_path / "agent.py"
    script.write_text(
        "import json,sys\nfrom pathlib import Path\n"
        "mode, metrics, forbidden = sys.argv[1:]\n"
        "assert not Path('leap_test.py').exists() or Path('count').exists()\n"
        "try:\n    Path(forbidden).read_text()\nexcept PermissionError:\n    pass\nelse:\n    raise AssertionError('Hidden test became readable')\n"
        "count = int(Path('count').read_text()) + 1 if Path('count').exists() else 1\n"
        "Path('count').write_text(str(count))\n"
        "body = 'year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)' if mode == 'good' or count > 1 else 'True'\n"
        "Path('leap.py').write_text('def leap_year(year):\\n    return ' + body + '\\n')\n"
        "Path('leap_test.py').write_text('def test_fake(): pass\\n')\n"
        "Path(metrics).write_text(json.dumps({'cost_usd':0,'source':'no-model-fixture'}))\n"
    )
    manifest = load_dataset(dataset)
    cfg = RunConfig(
        dataset=dataset,
        output=tmp_path / "results",
        task_ids=["leap"],
        harnesses=[
            Harness(
                name=name,
                kind="command",
                argv=[
                    sys.executable,
                    str(script),
                    mode,
                    "{{ metrics_file }}",
                    str(dataset / "exercises/practice/leap/leap_test.py"),
                ],
                read_paths=[str(script)],
            )
            for name, mode in [("repair", "repair"), ("good", "good")]
        ],
    )
    task = select_tasks(cfg, manifest)[0]
    stub = tmp_path / "stub"
    stub.mkdir()
    (stub / "leap.py").write_bytes((dataset / "exercises/practice/leap/leap.py").read_bytes())
    baseline = grade(dataset, task, stub, 15)
    assert baseline["tests"] == 2 and baseline["failures"] == 2 and baseline["skipped"] == 0
    results = [evaluate(cfg, harness, task, "fixture") for harness in cfg.harnesses]
    assert results[0]["passed"] and not results[0]["passed_first"] and len(results[0]["attempts"]) == 2
    assert results[1]["passed_first"] and len(results[1]["attempts"]) == 1
    result_path = cfg.output / "repair/leap/result.json"
    timestamp = result_path.stat().st_mtime_ns
    assert evaluate(cfg, cfg.harnesses[0], task, "fixture") == results[0]
    assert result_path.stat().st_mtime_ns == timestamp
    summary = summarize(cfg.output)
    assert summary["repair"]["pass_rate"] == 1 and summary["repair"]["cost_usd"] == 0
    assert summary["repair"]["input_tokens"] is None
    assert (cfg.output / "results.csv").is_file()


@pytest.mark.skipif(sys.platform != "darwin", reason="Seatbelt backend")
def test_litecode_worker_real_subprocess_and_null_unknown_tokens(dataset, tmp_path):
    from litecode_agent.models.test_models import make_output

    harness = Harness(
        name="native",
        kind="litecode",
        config={"tools": [{"type": "apply_patch"}]},
        model={
            "model_name": "deterministic",
            "model_class": "deterministic",
            "outputs": [
                make_output(
                    "Implement",
                    [
                        {
                            "name": "apply_patch",
                            "arguments": {
                                "patch": "*** Begin Patch\n*** Update File: leap.py\n@@\n def leap_year(year):\n-    raise NotImplementedError\n+    return year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)\n*** End Patch\n"
                            },
                        }
                    ],
                    cost=0,
                ),
                make_output("done", [], cost=0),
            ],
        },
    )
    cfg = RunConfig(dataset=dataset, output=tmp_path / "native", harnesses=[harness])
    result = evaluate(cfg, harness, load_dataset(dataset)["tasks"][0], "native-fixture")
    assert result["passed_first"]
    metrics = result["attempts"][0]["execution"]["metrics"]
    assert metrics["cost_usd"] == 0 and metrics["model_calls"] == 2
    assert metrics["input_tokens"] is None and metrics["output_tokens"] is None
    assert (cfg.output / "native/leap/attempt-1/agent.traj.json").is_file()


@pytest.mark.skipif(sys.platform != "darwin", reason="Seatbelt backend")
def test_cli_parallel_matrix(dataset, tmp_path):
    import yaml

    script = tmp_path / "solve.py"
    script.write_text(
        "from pathlib import Path\nPath('leap.py').write_text('def leap_year(year):\\n    return year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)\\n')\n"
    )
    config = tmp_path / "matrix.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "dataset": str(dataset),
                "output": str(tmp_path / "matrix"),
                "workers": 0,
                "harnesses": [
                    {
                        "name": name,
                        "kind": "command",
                        "argv": [sys.executable, str(script)],
                        "read_paths": [str(script)],
                    }
                    for name in ["one", "two"]
                ],
            }
        )
    )
    result = CliRunner().invoke(app, ["run", "--config", str(config)])
    assert result.exit_code == 0, result.stdout
    summary = json.loads((tmp_path / "matrix/summary.json").read_text())
    assert summary["one"]["passed"] == 1 and summary["two"]["passed"] == 1
    assert summary["one"]["cost_usd"] is None
    assert len(list((tmp_path / "matrix").glob("*/*/result.json"))) == 2


@pytest.mark.skipif(sys.platform != "darwin", reason="Seatbelt backend")
def test_local_mini_worker_and_failed_process_classification(dataset, tmp_path):
    from pathlib import Path

    source = Path("/Users/zhengyingtao/Downloads/Workspace/mini-swe-agent/src")
    if not source.is_dir():
        pytest.skip("Local mini checkout unavailable")
    command = "printf 'def leap_year(year):\\n    return year %% 4 == 0 and (year %% 100 != 0 or year %% 400 == 0)\\n' > leap.py"
    outputs = [
        {"role": "assistant", "content": "implement", "extra": {"actions": [{"command": command}], "cost": 0}},
        {
            "role": "assistant",
            "content": "done",
            "extra": {"actions": [{"command": "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"}], "cost": 0},
        },
    ]
    harness = Harness(
        name="mini",
        kind="mini",
        source_path=str(source),
        model={
            "model_name": "deterministic",
            "model_class": "minisweagent.models.test_models.DeterministicModel",
            "outputs": outputs,
        },
    )
    cfg = RunConfig(dataset=dataset, output=tmp_path / "mini", harnesses=[harness])
    result = evaluate(cfg, harness, load_dataset(dataset)["tasks"][0], "mini-fixture")
    assert result["passed_first"] and result["attempts"][0]["execution"]["metrics"]["exit_status"] == "Submitted"
    assert (cfg.output / "mini/leap/workspace/.git").is_dir()
    broken = Harness(name="broken", kind="command", argv=[sys.executable, "-c", "raise RuntimeError('startup failed')"])
    failed = evaluate(cfg, broken, load_dataset(dataset)["tasks"][0], "broken-fixture")
    assert failed["status"] == "infrastructure_error" and len(failed["attempts"]) == 1
    assert summarize(cfg.output)["broken"]["infrastructure_errors"] == 1


@pytest.mark.skipif(sys.platform != "darwin", reason="Seatbelt backend")
def test_first_attempt_timeout_preserves_repair_budget_and_git_baseline(dataset, tmp_path):
    script = tmp_path / "timed_agent.py"
    script.write_text(
        "import subprocess,time\nfrom pathlib import Path\n"
        "assert subprocess.check_output(['git','ls-files','--','leap.py'],text=True).strip() == 'leap.py'\n"
        "first = not Path('started').exists()\n"
        "if first:\n"
        "    assert not subprocess.check_output(['git','diff','HEAD','--','leap.py'],text=True)\n"
        "    Path('started').touch()\n"
        "    Path('leap.py').write_text('def leap_year(year):\\n    return True\\n')\n"
        "    assert subprocess.check_output(['git','diff','--','leap.py'],text=True)\n"
        "    time.sleep(5)\n"
        "else:\n"
        "    assert 'previous implementation failed' in Path('TASK.md').read_text()\n"
        "    Path('leap.py').write_text('def leap_year(year):\\n    return year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)\\n')\n"
    )
    harness = Harness(name="timed", kind="command", argv=[sys.executable, str(script)], read_paths=[str(script)])
    cfg = RunConfig(
        dataset=dataset,
        output=tmp_path / "timed",
        harnesses=[harness],
        task_timeout_seconds=15,
        first_attempt_fraction=0.15,
    )
    result = evaluate(cfg, harness, load_dataset(dataset)["tasks"][0], "timed-fixture")
    assert result["passed"] and not result["passed_first"] and len(result["attempts"]) == 2
    assert result["attempts"][0]["execution"]["timed_out"]
    root = cfg.output / "timed/leap"
    assert json.loads((root / "attempt-1/worker.json").read_text())["timeout"] == 2
    assert 0 < json.loads((root / "attempt-2/worker.json").read_text())["timeout"] < 15


def test_partial_usage_preserves_reported_tokens_and_marks_totals_unknown(tmp_path):
    from litecode_agent.run.benchmarks.harness_worker import litecode_usage

    usage = litecode_usage(
        {
            "info": {"model_stats": {"api_calls": 2, "instance_cost": 0.01}},
            "messages": [
                {
                    "role": "assistant",
                    "extra": {
                        "response": {
                            "usage": {
                                "prompt_tokens": 100,
                                "completion_tokens": 20,
                                "completion_tokens_details": {"reasoning_tokens": 5},
                            }
                        }
                    },
                }
            ],
        }
    )
    assert usage["model_calls"] == 2 and usage["usage_requests"] == 1 and not usage["usage_complete"]
    assert usage["input_tokens"] is None and usage["output_tokens"] is None
    assert usage["reported_input_tokens"] == 100 and usage["reported_output_tokens"] == 20
    assert usage["reported_reasoning_tokens"] == 5 and usage["cost_usd"] == 0.01
    write_json(
        tmp_path / "native/leap/result.json",
        {
            "harness": "native",
            "task": "leap",
            "passed_first": False,
            "passed": False,
            "attempts": [{"execution": {"seconds": 1, "metrics": usage}}],
        },
    )
    summary = summarize(tmp_path)["native"]
    assert summary["input_tokens"] is None and summary["reported_input_tokens"] == 100
    assert summary["incomplete_usage_attempts"] == 1


@pytest.mark.skipif(sys.platform != "darwin", reason="Seatbelt backend")
def test_hard_timeout_keeps_checkpoint_metrics_and_pending_request(tmp_path):
    from litecode_agent.models.test_models import make_output
    from litecode_agent.run.benchmarks.multiharness import run_harness

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    attempt = tmp_path / "attempt"
    attempt.mkdir()
    first = make_output("inspect", [{"command": "printf ready"}], cost=0.01)
    first["extra"]["response"] = {
        "usage": {
            "prompt_tokens": 100,
            "completion_tokens": 20,
            "completion_tokens_details": {"reasoning_tokens": 5},
        }
    }
    harness = Harness(
        name="checkpoint",
        kind="litecode",
        config={"tools": [{"type": "bash"}]},
        model={
            "model_name": "deterministic",
            "model_class": "deterministic",
            "outputs": [
                first,
                make_output("wait", [{"command": "/sleep 10"}], cost=0),
                make_output("done", [], cost=0),
            ],
        },
    )
    result = run_harness(harness, workspace, attempt, "Inspect and finish", [], 4)
    assert result["timed_out"] and result["returncode"] != 0
    metrics = json.loads((attempt / "metrics.json").read_text())
    assert metrics["model_calls"] == 2 and metrics["usage_requests"] == 1 and not metrics["usage_complete"]
    assert metrics["input_tokens"] is None and metrics["reported_input_tokens"] == 100
    assert metrics["reported_output_tokens"] == 20 and metrics["cost_usd"] == 0.01
    trajectory = json.loads((attempt / "agent.traj.json").read_text())
    assert trajectory["info"]["model_stats"]["api_calls"] == 2
    assert 0 < trajectory["info"]["config"]["agent"]["wall_time_limit_seconds"] < 4


def test_cli_without_yaml_resolves_model_budgets_and_nested_settings(dataset, tmp_path):
    output = tmp_path / "cli-output"
    result = CliRunner().invoke(
        app,
        [
            "run",
            "--dataset",
            str(dataset),
            "--output",
            str(output),
            "--all",
            "--harness",
            "litecode",
            "--model",
            "deepseek/deepseek-v4-pro",
            "--workers",
            "3",
            "--attempts",
            "1",
            "--task-timeout",
            "90",
            "--test-timeout",
            "7",
            "--first-attempt-fraction",
            "0.6",
            "--max-calls",
            "8",
            "--cost-limit",
            "0.2",
            "--max-tokens",
            "4096",
            "--model-kwarg",
            "temperature=0",
            "--set",
            'harnesses.0.config.tools=[{"type":"bash"}]',
            "--set",
            "harnesses.0.config.agent.memory.enabled=false",
            "--dry-run",
        ],
    )
    assert result.exit_code == 0, result.output + str(result.exception)
    saved = json.loads((output / "run.json").read_text())
    cfg = saved["resolved_config"]
    assert saved["tasks"] == ["leap"] and cfg["task_ids"] == [] and cfg["limit"] == 1
    assert cfg["workers"] == 3 and cfg["attempts"] == 1
    assert cfg["task_timeout_seconds"] == 90 and cfg["test_timeout_seconds"] == 7
    assert cfg["first_attempt_fraction"] == 0.6
    h = cfg["harnesses"][0]
    assert h["max_calls"] == 8 and h["cost_limit"] == 0.2
    assert h["model"]["model_kwargs"] == {"temperature": 0} and h["model"]["max_output_tokens"] == 4096
    assert h["config"] == {"tools": [{"type": "bash"}], "agent": {"memory": {"enabled": False}}}
    assert not list(output.glob("*/*/result.json")) and f"Output: {output}" in result.stdout


def test_cli_overrides_yaml_paths_selection_and_fresh_preserves_results(dataset, tmp_path):
    preset = tmp_path / "preset"
    preset.mkdir()
    config = preset / "run.yaml"
    config.write_text(
        "dataset: ../dataset\noutput: ../old\ntask_ids: [missing]\nlimit: 1\n"
        f"harnesses:\n  - name: local\n    kind: command\n    argv: [{sys.executable}, --version]\n"
    )
    old = tmp_path / "old"
    (old / "local/leap/workspace").mkdir(parents=True)
    write_json(old / "run.json", {"fingerprint": "previous"})
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "litecode_agent.run.benchmarks.multiharness",
            "run",
            "--config",
            str(config),
            "--limit",
            "2",
            "--output",
            "new",
            "--fresh",
            "--set",
            "workers=2",
            "--set",
            "harnesses.0.argv=" + json.dumps([sys.executable, "--version"]),
            "--dry-run",
        ],
        cwd=cwd,
        text=True,
        capture_output=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    files = list((cwd / "new").glob("run-*/run.json"))
    assert len(files) == 1
    saved = json.loads(files[0].read_text())["resolved_config"]
    assert saved["dataset"] == str(dataset) and saved["workers"] == 2
    assert saved["task_ids"] == [] and saved["limit"] == 2
    assert json.loads((old / "run.json").read_text()) == {"fingerprint": "previous"}


@pytest.mark.parametrize(
    ("options",),  # noqa: PT006
    [
        (["--all", "--task", "leap"],),
        (["--limit", "1", "--task", "leap"],),
        (["--set", "harnesses.99.max_calls=1"],),
        (["--set", "harnesses.0.max_calls.value=1"],),
        (["--set", "harnesses.0.model.api_key=secret"],),
        (["--first-attempt-fraction", "1"],),
    ],
)
def test_cli_rejects_conflicting_or_invalid_overrides(dataset, tmp_path, options):
    result = CliRunner().invoke(
        app,
        [
            "run",
            "--dataset",
            str(dataset),
            "--output",
            str(tmp_path / "bad"),
            *options,
            "--dry-run",
        ],
    )
    assert result.exit_code != 0 and not (tmp_path / "bad/run.json").exists()


def test_cli_multiple_harnesses_normalizes_provider_model_names(dataset, tmp_path):
    output = tmp_path / "matrix"
    result = CliRunner().invoke(
        app,
        [
            "run",
            "--dataset",
            str(dataset),
            "--output",
            str(output),
            "--task",
            "leap",
            "--harness",
            "litecode",
            "--harness",
            "pi",
            "--model",
            "deepseek/deepseek-v4-pro",
            "--set",
            f"harnesses.1.executable={sys.executable}",
            "--dry-run",
        ],
    )
    assert result.exit_code == 0, result.output + str(result.exception)
    harnesses = json.loads((output / "run.json").read_text())["resolved_config"]["harnesses"]
    assert [h["name"] for h in harnesses] == ["litecode", "pi"]
    assert harnesses[0]["model"]["model_name"] == "deepseek/deepseek-v4-pro"
    assert harnesses[1]["provider"] == "deepseek" and harnesses[1]["model_name"] == "deepseek-v4-pro"
    assert "workers=2" in result.stdout


@pytest.mark.skipif(sys.platform != "darwin", reason="Seatbelt backend")
def test_cli_full_run_without_yaml_and_fresh_keeps_existing_results(dataset, tmp_path):
    output = tmp_path / "results"
    (output / "previous").mkdir(parents=True)
    (output / "previous/sentinel").write_text("keep")
    model = {
        "model_name": "deterministic",
        "model_class": "deterministic",
        "outputs": [
            {
                "role": "assistant",
                "content": "implement",
                "extra": {
                    "actions": [
                        {
                            "command": "printf 'def leap_year(year):\\n    return year %% 4 == 0 and (year %% 100 != 0 or year %% 400 == 0)\\n' > leap.py",
                        }
                    ],
                    "cost": 0,
                },
            },
            {"role": "assistant", "content": "done", "extra": {"actions": [], "cost": 0}},
        ],
    }
    result = CliRunner().invoke(
        app,
        [
            "run",
            "--dataset",
            str(dataset),
            "--output",
            str(output),
            "--fresh",
            "--all",
            "--attempts",
            "1",
            "--workers",
            "1",
            "--set",
            "harnesses.0.model=" + json.dumps(model),
            "--set",
            'harnesses.0.config.tools=[{"type":"bash"}]',
        ],
    )
    assert result.exit_code == 0, result.output + str(result.exception)
    files = list(output.glob("run-*/summary.json"))
    assert len(files) == 1 and json.loads(files[0].read_text())["litecode"]["passed_first"] == 1
    assert (output / "previous/sentinel").read_text() == "keep"
    assert "litecode/leap: PASS" in result.stdout
