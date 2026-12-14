import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from litecode_agent.agents.default import DefaultAgent
from litecode_agent.environments.local import LocalEnvironment
from litecode_agent.models.test_models import DeterministicToolcallModel
from litecode_agent.tools import (
    ToolArgumentError,
    ToolCall,
    ToolContext,
    ToolRegistry,
    ToolResult,
    get_tool_class,
    get_tools,
)
from litecode_agent.tools.apply_unified_diff import ApplyUnifiedDiffTool
from litecode_agent.tools.git_diff import GitDiffTool
from litecode_agent.tools.read_file import ReadFileTool
from litecode_agent.tools.run_test import RunTestArguments, RunTestTool
from litecode_agent.tools.search_code import SearchCodeTool

TOOL_NAMES = [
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


def context(path: Path) -> ToolContext:
    return ToolContext(
        LocalEnvironment(cwd=str(path), env={"PATH": f"{Path(sys.executable).parent}:{os.environ['PATH']}"})
    )


def execute(tool, arguments: dict, tool_context: ToolContext):
    return ToolRegistry([tool]).execute(ToolCall("test-call", tool.name, arguments), tool_context)


@pytest.fixture
def repository(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    (repo / "sample.py").write_text("alpha = 1\nneedle = alpha\nomega = 3\n")
    subprocess.run(["git", "add", "sample.py"], cwd=repo, check=True)
    subprocess.run(
        ["git", "-c", "user.name=Test", "-c", "user.email=test@example.com", "commit", "-qm", "initial"],
        cwd=repo,
        check=True,
    )
    return repo


def test_default_tools_have_stable_order_and_generated_schemas():
    registry = get_tools()
    assert registry.names == TOOL_NAMES
    assert [spec["function"]["name"] for spec in registry.specs()] == TOOL_NAMES
    assert all(spec["function"]["parameters"]["additionalProperties"] is False for spec in registry.specs())
    assert [spec["name"] for spec in registry.specs(style="responses")] == TOOL_NAMES
    assert all(get_tool_class(name) is not None for name in TOOL_NAMES)


def test_textbased_config_only_enables_bash():
    config = yaml.safe_load(Path("src/litecode_agent/config/litecode_textbased.yaml").read_text())
    assert get_tools(config["tools"]).names == ["bash"]


def test_default_config_enables_structured_submit():
    config = yaml.safe_load(Path("src/litecode_agent/config/litecode.yaml").read_text())
    assert get_tools(config["tools"]).names == [
        "search_code",
        "read_file",
        "edit_file",
        "write_file",
        "bash",
    ]
    for overlay in ("chatgpt.yaml", "openai_proxy.yaml"):
        gpt_config = yaml.safe_load(Path(f"src/litecode_agent/config/{overlay}").read_text())
        assert get_tools(gpt_config["tools"]).names == [
            "search_code",
            "read_file",
            "apply_patch",
            "write_file",
            "bash",
        ]
    assert "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT" not in config["agent"]["instance_template"]


@pytest.mark.parametrize(("path",), [("/etc/passwd",), ("../secret",), ("src/../../secret",), ("",)])  # noqa: PT006
def test_workspace_tools_reject_unsafe_paths(path: str, tmp_path: Path):
    with pytest.raises(ToolArgumentError, match="workspace-relative path"):
        execute(ReadFileTool(), {"path": path}, context(tmp_path))


def test_search_code_returns_bounded_matches_and_no_match_is_success(tmp_path: Path):
    for index in range(5):
        (tmp_path / f"file_{index}.py").write_text(f"needle = {index}\n")
    result = execute(
        SearchCodeTool(),
        {"query": "needle", "path": ".", "file_pattern": "*.py", "max_results": 2},
        context(tmp_path),
    )
    assert result.success and result.metadata["matches"] == 5 and result.metadata["truncated"]
    assert len(result.output.splitlines()) == 2
    no_match = execute(SearchCodeTool(), {"query": "does_not_exist", "path": "."}, context(tmp_path))
    assert no_match.success and no_match.metadata["matches"] == 0 and no_match.output == ""


def test_search_query_cannot_inject_shell_commands(tmp_path: Path):
    (tmp_path / "code.py").write_text("safe = True\n")
    result = execute(
        SearchCodeTool(),
        {"query": "; touch injected", "path": "."},
        context(tmp_path),
    )
    assert result.success and not (tmp_path / "injected").exists()


@pytest.mark.parametrize(
    ("arguments",),  # noqa: PT006
    [({"query": "needle\x00other"},), ({"query": "needle", "file_pattern": "*.py\x00"},)],
)
def test_search_rejects_nul_before_process_launch(tmp_path: Path, arguments: dict):
    (tmp_path / "code.py").write_text("needle\n")
    with pytest.raises(ToolArgumentError, match="NUL characters"):
        execute(SearchCodeTool(), arguments, context(tmp_path))
    assert (tmp_path / "code.py").read_text() == "needle\n"


def test_search_and_read_reject_symlink_escape(tmp_path: Path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (tmp_path / "secret.txt").write_text("secret")
    (workspace / "outside").symlink_to(tmp_path / "secret.txt")
    for tool, arguments in (
        (SearchCodeTool(), {"query": "secret", "path": "outside"}),
        (ReadFileTool(), {"path": "outside"}),
    ):
        assert not execute(tool, arguments, context(workspace)).success


def test_read_file_returns_requested_numbered_lines(tmp_path: Path):
    (tmp_path / "example.txt").write_text("one\ntwo\nthree\nfour\n")
    result = execute(ReadFileTool(), {"path": "example.txt", "start_line": 2, "end_line": 3}, context(tmp_path))
    assert result.success
    assert "     2 | two" in result.output and "     3 | three" in result.output
    assert "one" not in result.output and result.metadata["start_line"] == 2


def test_read_file_rejects_large_ranges_and_binary_files(tmp_path: Path):
    (tmp_path / "binary.bin").write_bytes(b"\x00\x01\x02")
    with pytest.raises(ToolArgumentError, match="at most 400 lines"):
        execute(ReadFileTool(), {"path": "binary.bin", "start_line": 1, "end_line": 401}, context(tmp_path))
    result = execute(ReadFileTool(), {"path": "binary.bin"}, context(tmp_path))
    assert not result.success and "Binary file" in result.output


def test_apply_patch_modifies_and_creates_files_atomically(repository: Path):
    patch = """diff --git a/sample.py b/sample.py
--- a/sample.py
+++ b/sample.py
@@ -1,3 +1,3 @@
-alpha = 1
+alpha = 2
 needle = alpha
 omega = 3
diff --git a/new.txt b/new.txt
new file mode 100644
--- /dev/null
+++ b/new.txt
@@ -0,0 +1 @@
+created
"""
    result = execute(ApplyUnifiedDiffTool(), {"patch": patch}, context(repository))
    assert result.success and result.metadata["changed_files"] == ["sample.py", "new.txt"]
    assert (repository / "sample.py").read_text().startswith("alpha = 2")
    assert (repository / "new.txt").read_text() == "created\n"
    assert subprocess.run(["git", "diff", "--cached", "--quiet"], cwd=repository).returncode == 0


def test_invalid_patch_leaves_repository_unchanged(repository: Path):
    before = (repository / "sample.py").read_text()
    result = execute(
        ApplyUnifiedDiffTool(),
        {"patch": "--- a/sample.py\n+++ b/sample.py\n@@ -99,1 +99,1 @@\n-nope\n+changed\n"},
        context(repository),
    )
    assert not result.success and (repository / "sample.py").read_text() == before
    assert "edit_file" not in result.output
    with pytest.raises(ToolArgumentError, match="workspace-relative path"):
        execute(
            ApplyUnifiedDiffTool(),
            {"patch": "--- a/ok\n+++ ../../outside\n@@ -0,0 +1 @@\n+x\n"},
            context(repository),
        )


def test_apply_patch_explains_unsupported_format(repository: Path):
    patch = "*** Begin Patch\n*** Update File: sample.py\n@@\n-alpha = 1\n+alpha = 2\n*** End Patch\n"
    with pytest.raises(ToolArgumentError, match="use a unified diff"):
        execute(ApplyUnifiedDiffTool(), {"patch": patch}, context(repository))
    assert (repository / "sample.py").read_text().startswith("alpha = 1")


def test_apply_patch_recounts_incorrect_hunk_lengths(repository: Path):
    patch = """--- a/sample.py
+++ b/sample.py
@@ -1,7 +1,7 @@
-alpha = 1
+alpha = 2
 needle = alpha
 omega = 3
"""
    assert execute(ApplyUnifiedDiffTool(), {"patch": patch}, context(repository)).success
    assert (repository / "sample.py").read_text().startswith("alpha = 2")


def test_run_test_reports_success_failure_and_timeout(tmp_path: Path):
    (tmp_path / "test_demo.py").write_text("def test_pass():\n    assert True\n\ndef test_fail():\n    assert False\n")
    passed = execute(
        RunTestTool(),
        {"runner": "pytest", "path": "test_demo.py", "test_name": "test_pass"},
        context(tmp_path),
    )
    failed = execute(
        RunTestTool(),
        {"runner": "pytest", "path": "test_demo.py", "test_name": "test_fail"},
        context(tmp_path),
    )
    (tmp_path / "test_slow.py").write_text("import time\n\ndef test_slow():\n    time.sleep(5)\n")
    timed_out = execute(
        RunTestTool(),
        {"runner": "pytest", "path": "test_slow.py", "timeout": 1},
        context(tmp_path),
    )
    assert passed.success and passed.metadata["passed"] == 1 and passed.metadata["runner"] == "pytest"
    assert not failed.success and failed.metadata["failed"] == 1
    assert not timed_out.success and timed_out.metadata["timed_out"]
    assert all("duration" in result.metadata for result in (passed, failed, timed_out))


def test_run_test_rejects_shell_operators_and_builds_supported_commands(tmp_path: Path):
    with pytest.raises(ToolArgumentError, match="shell operators"):
        execute(
            RunTestTool(),
            {"runner": "pytest", "extra_args": ["-q; touch injected"]},
            context(tmp_path),
        )
    assert RunTestTool.command(RunTestArguments(runner="go", path="pkg", test_name="TestOne")) == [
        "go",
        "test",
        "pkg",
        "-run",
        "TestOne",
    ]
    assert RunTestTool.command(RunTestArguments(runner="cargo", path="crate")) == [
        "cargo",
        "test",
        "--manifest-path",
        "crate/Cargo.toml",
    ]


def test_run_test_rejects_symlink_escape(tmp_path: Path):
    workspace = tmp_path / "workspace"
    outside = tmp_path / "outside"
    workspace.mkdir()
    outside.mkdir()
    (outside / "test_outside.py").write_text("def test_outside():\n    assert True\n")
    (workspace / "outside").symlink_to(outside)
    result = execute(RunTestTool(), {"runner": "pytest", "path": "outside/test_outside.py"}, context(workspace))
    assert not result.success and "Path escapes the workspace" in result.output


def test_git_diff_reports_unstaged_staged_untracked_and_clean(repository: Path):
    clean = execute(GitDiffTool(), {}, context(repository))
    assert clean.success and clean.metadata["changed_files"] == 0
    (repository / "sample.py").write_text("alpha = 2\nneedle = alpha\nomega = 3\n")
    (repository / "untracked.txt").write_text("new\n")
    unstaged = execute(GitDiffTool(), {}, context(repository))
    assert unstaged.success and unstaged.metadata["changed_files"] == 2
    assert unstaged.metadata["untracked_files"] == 1 and "-alpha = 1" in unstaged.output
    subprocess.run(["git", "add", "sample.py"], cwd=repository, check=True)
    staged = execute(GitDiffTool(), {"staged": True}, context(repository))
    assert staged.success and "+alpha = 2" in staged.output


def test_git_diff_fails_outside_repository_and_truncates(repository: Path, tmp_path: Path):
    assert not execute(GitDiffTool(), {}, context(tmp_path)).success
    (repository / "sample.py").write_text("x" * 3000)
    result = execute(GitDiffTool(), {"max_chars": 1000}, context(repository))
    assert result.success and result.metadata["truncated"] and len(result.output) == 1000


@pytest.mark.parametrize(
    ("names",),  # noqa: PT006
    [
        (["search_code", "read_file", "edit_file", "write_file", "bash"],),
        (TOOL_NAMES,),
        ([],),
    ],
)
def test_default_prompt_tracks_enabled_tools_and_output_recovery(tmp_path: Path, names: list[str]):
    config = yaml.safe_load(Path("src/litecode_agent/config/litecode.yaml").read_text())
    agent = DefaultAgent(
        DeterministicToolcallModel(outputs=[]),
        LocalEnvironment(cwd=str(tmp_path)),
        tools=get_tools([{"type": name} for name in names]),
        **config["agent"],
    )
    prompt = agent._render_template(agent.config.system_template)
    for name in (
        "search_code",
        "read_file",
        "edit_file",
        "write_file",
        "apply_patch",
        "apply_unified_diff",
        "run_test",
        "git_diff",
        "update_memory",
        "bash",
    ):
        assert (name in prompt) == (name in names)
    output = agent.prepare_tool_output("bash", ToolResult("long output\n" * 2000, True))
    assert ("Use read_output(" in output.output) == ("read_output" in names)
    assert output.metadata["output_id"]
