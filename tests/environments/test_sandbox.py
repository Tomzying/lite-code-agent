import os
import platform
import shlex
import sys
from pathlib import Path

import pytest

from litecode_agent.agents.subagent import finding
from litecode_agent.environments.sandbox import SandboxEnvironment

pytestmark = pytest.mark.skipif(platform.system() != "Darwin", reason="macOS Seatbelt backend")


@pytest.fixture
def sandbox(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    return SandboxEnvironment(cwd=str(workspace), env={"PATH": str(Path(sys.executable).parent) + ":/usr/bin:/bin"})


def test_workspace_write_and_outside_read_write_denial(sandbox, tmp_path):
    outside = tmp_path / "private-data.txt"
    outside.write_text("TEST-SENTINEL-NOT-A-REAL-SECRET")
    assert sandbox.execute({"command": "printf inside > created.txt; cat created.txt"})["output"] == "inside"
    assert (sandbox.workspace / "created.txt").read_text() == "inside"
    denied = sandbox.execute({"command": f"cat {shlex.quote(str(outside))}"})
    assert denied["returncode"] != 0 and "TEST-SENTINEL" not in denied["output"]
    denied = sandbox.execute({"command": f"printf changed > {shlex.quote(str(outside))}"})
    assert denied["returncode"] != 0 and outside.read_text() == "TEST-SENTINEL-NOT-A-REAL-SECRET"
    (sandbox.workspace / "link").symlink_to(outside)
    assert sandbox.execute({"command": "cat link"})["returncode"] != 0


def test_child_process_and_network_are_restricted(sandbox, tmp_path):
    outside = tmp_path / "child-target"
    code = f"from pathlib import Path; Path({str(outside)!r}).write_text('escape')"
    assert sandbox.execute({"command": shlex.join([sys.executable, "-c", code])})["returncode"] != 0
    assert not outside.exists()
    code = "import socket; socket.socket().bind(('127.0.0.1',0))"
    result = sandbox.execute({"command": shlex.join([sys.executable, "-c", code])})
    assert result["returncode"] != 0 and "Operation not permitted" in result["output"]


def test_secrets_env_and_policy_are_protected(sandbox):
    (sandbox.workspace / ".env").write_text("SYNTHETIC-SECRET")
    (sandbox.workspace / ".git").mkdir()
    (sandbox.workspace / ".git" / "config").write_text("original")
    assert sandbox.execute({"command": "cat .env"})["returncode"] != 0
    assert sandbox.execute({"command": "echo changed > .git/config"})["returncode"] != 0
    result = sandbox.execute({"command": f"echo changed > {shlex.quote(str(sandbox.profile_path))}"})
    assert result["returncode"] != 0
    original = os.environ.get("LITECODE_TEST_SECRET")
    os.environ["LITECODE_TEST_SECRET"] = "SYNTHETIC-NO-INHERIT"
    try:
        assert sandbox.execute({"command": 'printf %s "$LITECODE_TEST_SECRET"'})["output"] == ""
    finally:
        if original is None:
            os.environ.pop("LITECODE_TEST_SECRET", None)
        else:
            os.environ["LITECODE_TEST_SECRET"] = original
    assert sandbox.command_env()["HOME"] == str(sandbox.temp)
    assert sandbox.serialize()["sandbox_policy"]["fail_closed"]


def test_runtime_tests_and_git_diff_work(sandbox):
    (sandbox.workspace / "test_demo.py").write_text("def test_ok():\n    assert 2+2 == 4\n")
    result = sandbox.execute(
        {"command": f"{shlex.quote(sys.executable)} -m pytest -q -p no:cacheprovider test_demo.py"}
    )
    assert result["returncode"] == 0 and "1 passed" in result["output"]
    assert sandbox.execute({"command": "git init -q"})["returncode"] != 0
    assert sandbox.execute({"command": "pwd"})["returncode"] == 0


def test_fail_closed_and_explicit_grants(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    outside = tmp_path / "allowed"
    outside.mkdir()
    env = SandboxEnvironment(cwd=str(workspace), write_paths=[str(outside)])
    assert env.execute({"command": f"echo allowed > {shlex.quote(str(outside / 'file'))}"})["returncode"] == 0
    with pytest.raises(ValueError):
        SandboxEnvironment(cwd="/")


def test_git_diff_and_specialized_tools_use_same_boundary(tmp_path):
    import subprocess

    from litecode_agent.tools import ToolCall, ToolContext, get_tools

    workspace = tmp_path / "repo"
    workspace.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=workspace, check=True)
    (workspace / "code.py").write_text("value = 1\n")
    subprocess.run(["git", "add", "code.py"], cwd=workspace, check=True)
    subprocess.run(
        ["git", "-c", "user.name=Test", "-c", "user.email=test@example.invalid", "commit", "-qm", "initial"],
        cwd=workspace,
        check=True,
    )
    env = SandboxEnvironment(cwd=str(workspace))
    context = ToolContext(env)
    registry = get_tools()
    patch = "*** Begin Patch\n*** Update File: code.py\n@@\n-value = 1\n+value = 2\n*** End Patch\n"
    result = registry.execute(ToolCall("1", "apply_patch", {"patch": patch}), context)
    assert result.success
    result = registry.execute(ToolCall("2", "git_diff", {}), context)
    assert result.success and "+value = 2" in result.output
    result = registry.execute(ToolCall("3", "read_file", {"path": "code.py"}), context)
    assert result.success and "value = 2" in result.output


def test_shell_startup_injection_is_not_forwarded(sandbox):
    sandbox.config.env = {"BASH_ENV": "/anything", "ENV": "/anything", "DYLD_INSERT_LIBRARIES": "/anything"}
    assert all(key not in sandbox.command_env() for key in sandbox.config.env)
    assert sandbox.execute({"command": "echo clean"})["output"] == "clean\n"


def test_invalid_profile_fails_closed_and_cannot_rename_secrets(sandbox):
    class InvalidProfileSandbox(SandboxEnvironment):
        def profile(self):
            return "(version 1)(invalid-policy-operation)"

    from litecode_agent.environments.sandbox import SandboxUnavailable

    with pytest.raises(SandboxUnavailable, match="No unsandboxed fallback"):
        InvalidProfileSandbox(cwd=str(sandbox.workspace))
    (sandbox.workspace / ".env").write_text("TEST-SYNTHETIC")
    assert sandbox.execute({"command": "mv .env renamed; cat renamed"})["returncode"] != 0
    assert (sandbox.workspace / ".env").read_text() == "TEST-SYNTHETIC"
    assert sandbox.get_template_vars()["HOME"] == str(sandbox.temp)


def test_workspace_git_pointer_cannot_grant_external_reads(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    outside = tmp_path / "external"
    outside.mkdir()
    (outside / "secret").write_text("SYNTHETIC")
    (workspace / ".git").write_text(f"gitdir: {outside}\n")
    env = SandboxEnvironment(cwd=str(workspace))
    assert env.execute({"command": f"cat {shlex.quote(str(outside / 'secret'))}"})["returncode"] != 0


def test_script_directory_idiom_keeps_heredoc_in_workspace(sandbox, tmp_path):
    (sandbox.workspace / "module.py").write_text("value = 42\n")
    command = (
        'cd "$(dirname "$0")"; python3 - <<\'PY\'\n'
        + "# Exercise temporary-file handling with a larger here-document.\n" * 100
        + "from pathlib import Path\nfrom module import value\nassert value == 42\n"
        "Path('result.txt').write_text(str(value))\nprint('ok')\nPY"
    )
    result = sandbox.execute({"command": command})
    assert result["returncode"] == 0 and result["output"] == "ok\n"
    assert (sandbox.workspace / "result.txt").read_text() == "42"
    assert not (sandbox.workspace / ".litecode-command").exists()
    outside = tmp_path / "denied.txt"
    outside.write_text("unchanged")
    assert sandbox.execute({"command": f"echo changed > {shlex.quote(str(outside))}"})["returncode"] != 0
    assert outside.read_text() == "unchanged"


def test_read_only_workspace_and_verified_exploration_evidence(tmp_path):
    (tmp_path / "sample.py").write_text("pass\n")
    env = SandboxEnvironment(cwd=str(tmp_path), read_only=True)
    assert env.execute({"command": "echo changed > sample.py"})["returncode"] != 0
    assert env.execute({"command": "touch other.py"})["returncode"] != 0
    assert env.execute({"command": 'touch "$TMPDIR/scratch"'})["returncode"] == 0
    assert (tmp_path / "sample.py").read_text() == "pass\n"
    report = finding("Answered", "sample.py:1 sample.py:2 ../outside.py:1 missing.py:8", env)
    assert [ref.model_dump() for ref in report.evidence] == [{"path": "sample.py", "line": 1}]
    late = finding("Answered", "x" * 1200 + " sample.py:1", env)
    assert len(late.summary) == 1200 and late.evidence == report.evidence


def test_cancel_sandbox_process_group_preserves_partial_output_and_releases_workspace(sandbox):
    marker = sandbox.workspace / "started"
    sandbox.cancel_requested = marker.exists
    result = sandbox.execute({"command": "printf before; touch started; (sleep 0.5; touch orphan) & wait"})
    assert result["extra"]["cancelled"] and result["extra"]["sandbox"] == "seatbelt"
    assert result["output"] == "before" and result["returncode"] == -1
    assert sandbox.execute({"command": "touch unexpected"})["extra"]["cancelled"]
    sandbox.cancel_requested = None
    assert sandbox.execute({"command": "sleep 0.6; test ! -f orphan && test ! -f unexpected"})["returncode"] == 0
