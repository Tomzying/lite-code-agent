import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from litecode_agent.models.test_models import make_output
from litecode_agent.run.benchmarks.exercism_data import write_json
from litecode_agent.run.benchmarks.explicit_edit import (
    PATCH_EDIT_TASK_IDS,
    SOURCE_COMMIT,
    STRATIFIED_48_TASK_IDS,
    SYSTEM,
    TASK_IDS,
    app,
    export_tasks,
    grade_exact,
    request_blocked,
)
from litecode_agent.run.benchmarks.multiharness import Harness, run_harness

SOURCE = Path("downloads/explicit-edit-benchmark").resolve()
pytestmark = pytest.mark.skipif(not SOURCE.is_dir(), reason="Requires the pinned upstream Explicit Edit source")


def test_fixed_selection_and_upstream_byte_verifier(tmp_path):
    manifest = export_tasks(SOURCE, tmp_path / "manifest.json")
    assert manifest["source_commit"] == SOURCE_COMMIT and manifest["upstream_tasks"] == 226
    assert tuple(task["id"] for task in manifest["tasks"]) == TASK_IDS
    assert len({task["category"] for task in manifest["tasks"]}) == 21
    assert sum(task["variant"] == "unicode" for task in manifest["tasks"]) == 12
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    expected = tmp_path / "expected.json"
    write_json(expected, {"file.txt": "a\r\nb", "nested/keep": "same"})
    (workspace / "file.txt").write_bytes(b"a\r\nb")
    (workspace / "nested").mkdir()
    (workspace / "nested/keep").write_text("same")
    evaluation = {"source": str(SOURCE), "expected": str(expected)}
    assert grade_exact(workspace, evaluation)["passed"]
    (workspace / "file.txt").write_bytes(b"a\nb\n")
    (workspace / "empty-extra").mkdir()
    (workspace / "link").symlink_to(expected)
    report = grade_exact(workspace, evaluation)
    assert not report["passed"] and report["differingFiles"] == ["file.txt"]
    assert report["unexpectedFiles"] == ["empty-extra/"] and report["invalidEntries"] == ["link"]


def test_dry_run_selects_only_named_tasks(tmp_path):
    output = tmp_path / "targeted"
    selected = ["literal-1-crlf-unicode", "literal-1-quotes-unicode"]
    result = CliRunner().invoke(
        app,
        [
            "--source",
            str(SOURCE),
            "--output",
            str(output),
            "--model",
            "gpt-6-sol",
            "--dry-run",
            *[value for task in selected for value in ("--task", task)],
        ],
    )
    assert result.exit_code == 0, result.output
    assert "2 tasks × 2 tools" in result.output
    assert json.loads((output / "run.json").read_text())["selected_tasks"] == selected
    assert len(json.loads((output / "manifest.json").read_text())["tasks"]) == 24
    assert not list(output.glob("*/*/worker.json"))


def test_patch_edit_pilot_exports_fixed_tasks_and_repetitions(tmp_path):
    output = tmp_path / "patch-edit"
    result = CliRunner().invoke(
        app,
        ["--source", str(SOURCE), "--output", str(output), "--comparison", "edit", "--repetitions", "3", "--dry-run"],
    )
    assert result.exit_code == 0, result.output
    assert "8 tasks × 2 tools × 3 repetitions" in result.output
    assert (
        tuple(task["id"] for task in json.loads((output / "manifest.json").read_text())["tasks"]) == PATCH_EDIT_TASK_IDS
    )
    assert json.loads((output / "run.json").read_text())["tools"] == ["apply_patch", "edit_file"]


def test_patch_edit_pilot_accepts_explicit_ten_task_sample(tmp_path):
    output = tmp_path / "ten-tasks"
    selected = [*PATCH_EDIT_TASK_IDS, "literal-1-no-final-newline-plain", "move-between-10-unicode"]
    result = CliRunner().invoke(
        app,
        [
            "--source",
            str(SOURCE),
            "--output",
            str(output),
            "--comparison",
            "edit",
            "--repetitions",
            "1",
            "--workers",
            "10",
            "--dry-run",
            *[value for task in selected for value in ("--task", task)],
        ],
    )
    assert result.exit_code == 0, result.output
    assert "10 tasks × 2 tools × 1 repetitions" in result.output and "workers=10" in result.output
    assert [task["id"] for task in json.loads((output / "manifest.json").read_text())["tasks"]] == selected
    assert json.loads((output / "run.json").read_text())["selected_tasks"] == selected


def test_cli_selects_original_24_with_edit_file_and_24_workers(tmp_path):
    output = tmp_path / "original-24-edit"
    result = CliRunner().invoke(
        app,
        [
            "--source",
            str(SOURCE),
            "--output",
            str(output),
            "--task-set",
            "original-24",
            "--model-config",
            "src/litecode_agent/config/chatgpt.yaml",
            "--tool",
            "apply_patch",
            "--tool",
            "edit_file",
            "--repetitions",
            "1",
            "--workers",
            "24",
            "--model-timeout",
            "240",
            "--dry-run",
        ],
    )
    assert result.exit_code == 0, result.output
    assert "24 tasks × 2 tools × 1 repetitions" in result.output and "workers=24" in result.output
    assert tuple(task["id"] for task in json.loads((output / "manifest.json").read_text())["tasks"]) == TASK_IDS
    run = json.loads((output / "run.json").read_text())
    assert run["task_set"] == "original-24" and run["tools"] == ["apply_patch", "edit_file"]
    assert run["comparison"] == "custom" and run["workers"] == 24 and run["repetitions"] == 1
    assert run["model"] == "gpt-6-sol"
    assert run["model_config"]["model_kwargs"]["timeout"] == 240


def test_cli_selects_stratified_48_with_explicit_edit_tools(tmp_path):
    output = tmp_path / "stratified-48"
    result = CliRunner().invoke(
        app,
        [
            "--source",
            str(SOURCE),
            "--output",
            str(output),
            "--task-set",
            "stratified-48",
            "--tool",
            "apply_patch",
            "--tool",
            "edit_file",
            "--repetitions",
            "3",
            "--dry-run",
        ],
    )
    assert result.exit_code == 0, result.output
    assert "48 tasks × 2 tools × 3 repetitions" in result.output
    assert tuple(task["id"] for task in json.loads((output / "manifest.json").read_text())["tasks"]) == STRATIFIED_48_TASK_IDS


def test_request_failure_is_not_scored_as_edit_failure():
    result = {"execution": {"timed_out": False, "metrics": {"exit_status": "APIError", "usage_complete": False}}, "edit_calls": 0}
    assert request_blocked(result)
    result["execution"]["metrics"]["exit_status"] = "FormatError"
    assert not request_blocked(result)


def test_proxy_benchmark_requires_credential_before_creating_output(tmp_path):
    output = tmp_path / "proxy-run"
    result = CliRunner().invoke(
        app,
        ["--source", str(SOURCE), "--output", str(output), "--model-config", "src/litecode_agent/config/openai_proxy.yaml"],
        env={"OPENAI_PROXY_API_KEY": ""},
    )
    assert result.exit_code != 0 and "Set OPENAI_PROXY_API_KEY" in result.output
    assert not output.exists()


@pytest.mark.parametrize(("tool",), [("apply_patch",), ("apply_unified_diff",)])  # noqa: PT006
def test_real_worker_first_edit_checkpoint_and_final_grade(tmp_path, tool):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "file.py").write_text("value = 1\n")
    expected = tmp_path / "expected.json"
    write_json(expected, {"file.py": "value = 2\n"})
    outputs = []
    for old, new in ((1, 9), (9, 2)):
        patch = (
            f"*** Begin Patch\n*** Update File: file.py\n@@\n-value = {old}\n+value = {new}\n*** End Patch"
            if tool == "apply_patch"
            else f"--- a/file.py\n+++ b/file.py\n@@ -1 +1 @@\n-value = {old}\n+value = {new}\n"
        )
        outputs.append(make_output("edit", [{"name": tool, "arguments": {"patch": patch}}], cost=0))
    outputs.append(make_output("done", [], cost=0))
    harness = Harness(
        name=tool,
        kind="litecode",
        model={"model_name": "deterministic", "model_class": "deterministic", "outputs": outputs},
        config={"tools": [{"type": tool}], "agent": {"system_template": SYSTEM, "instance_template": "{{task}}"}},
    )
    evaluation = {"source": str(SOURCE), "expected": str(expected), "tool": tool}
    result = run_harness(
        harness,
        workspace,
        tmp_path,
        "Change value to 2",
        ["file.py"],
        30,
        prompt_file_in_workspace=False,
        exact_grade=evaluation,
    )
    assert result["returncode"] == 0 and result["metrics"]["model_calls"] == 3
    assert not json.loads((tmp_path / "first-edit.json").read_text())["passed"]
    assert grade_exact(workspace, evaluation)["passed"]
    assert {p.name for p in workspace.iterdir()} == {"file.py"}
    trajectory = (tmp_path / "agent.traj.json").read_text()
    assert str(expected) not in trajectory and '"expected"' not in trajectory


def test_first_edit_turn_includes_multiple_edit_file_calls(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "a.py").write_text("a = 1\n")
    (workspace / "b.py").write_text("b = 1\n")
    expected = tmp_path / "expected.json"
    write_json(expected, {"a.py": "a = 2\n", "b.py": "b = 2\n"})
    outputs = [
        make_output(
            "edit both files",
            [
                {"name": "edit_file", "arguments": {"path": name, "edits": [{"old_text": old, "new_text": new}]}}
                for name, old, new in (("a.py", "a = 1", "a = 2"), ("b.py", "b = 1", "b = 2"))
            ],
            cost=0,
        ),
        make_output("done", [], cost=0),
    ]
    harness = Harness(
        name="edit_file",
        kind="litecode",
        model={"model_name": "deterministic", "model_class": "deterministic", "outputs": outputs},
        config={
            "tools": [{"type": "edit_file"}],
            "agent": {"system_template": SYSTEM, "instance_template": "{{task}}"},
        },
    )
    evaluation = {"source": str(SOURCE), "expected": str(expected), "tool": "edit_file"}
    assert (
        run_harness(
            harness,
            workspace,
            tmp_path,
            "Change both values to 2",
            ["a.py", "b.py"],
            30,
            prompt_file_in_workspace=False,
            exact_grade=evaluation,
        )["returncode"]
        == 0
    )
    assert not json.loads((tmp_path / "first-edit.json").read_text())["passed"]
    assert json.loads((tmp_path / "first-edit-turn.json").read_text())["passed"]
    assert grade_exact(workspace, evaluation)["passed"]
