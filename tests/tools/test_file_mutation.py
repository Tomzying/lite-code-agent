import stat
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from litecode_agent.tools import ToolArgumentError, get_tools
from litecode_agent.tools.apply_patch import ApplyPatchTool
from litecode_agent.tools.apply_unified_diff import ApplyUnifiedDiffArguments, ApplyUnifiedDiffTool
from litecode_agent.tools.edit_file import EditFileTool
from litecode_agent.tools.write_file import WriteFileTool
from tests.tools.test_specialized_tools import context, execute


def test_edit_multiple_regions_preserves_bom_crlf_permissions_and_returns_diff(tmp_path: Path):
    target = tmp_path / "sample.py"
    target.write_bytes(b"\xef\xbb\xbfalpha = 1\r\nbeta = 2\r\n")
    target.chmod(0o751)
    result = execute(
        EditFileTool(),
        {
            "path": "sample.py",
            "edits": [
                {"old_text": "beta = 2\n", "new_text": "beta = 4\n"},
                {"old_text": "alpha = 1", "new_text": "alpha = 3"},
            ],
        },
        context(tmp_path),
    )
    assert result.success and result.metadata["changed_files"] == ["sample.py"]
    assert target.read_bytes() == b"\xef\xbb\xbfalpha = 3\r\nbeta = 4\r\n"
    assert stat.S_IMODE(target.stat().st_mode) == 0o751
    assert "-\ufeffalpha = 1" in result.output and "+beta = 4" in result.output
    assert not list(tmp_path.glob(".litecode-*"))


@pytest.mark.parametrize(
    ("edits", "error"),
    [
        ([{"old_text": "a", "new_text": "x"}], "multiple regions"),
        ([{"old_text": "abc", "new_text": "x"}, {"old_text": "bc", "new_text": "y"}], "overlap"),
        ([{"old_text": "abc", "new_text": "x"}, {"old_text": "missing", "new_text": "y"}], "not found"),
        ([{"old_text": "aa", "new_text": "x"}], "multiple regions"),
    ],
)
def test_invalid_edits_never_write(tmp_path: Path, edits: list[dict], error: str):
    target = tmp_path / "sample.txt"
    target.write_text("abc aaa\n")
    result = execute(EditFileTool(), {"path": target.name, "edits": edits}, context(tmp_path))
    assert not result.success and error in result.output
    assert target.read_text() == "abc aaa\n" and "changed_files" not in result.metadata


def test_edit_diagnostics_report_ambiguous_locations_and_closest_candidate(tmp_path: Path):
    target = tmp_path / "sample.txt"
    target.write_bytes(b"same\r\nexpected value\r\nsame\r\n")
    ambiguous = execute(
        EditFileTool(),
        {"path": target.name, "edits": [{"old_text": "same\n", "new_text": "changed\n"}]},
        context(tmp_path),
    )
    missing = execute(
        EditFileTool(),
        {"path": target.name, "edits": [{"old_text": "expect value\n", "new_text": "changed\n"}]},
        context(tmp_path),
    )
    assert not ambiguous.success and ambiguous.metadata["reason"] == "ambiguous_match"
    assert ambiguous.metadata["match_count"] == 2
    assert ambiguous.metadata["locations"] == [{"line": 1, "column": 1}, {"line": 3, "column": 1}]
    assert "multiple regions (2 matches)" in ambiguous.output and "line 3, column 1" in ambiguous.output
    assert not missing.success and missing.metadata["reason"] == "not_found"
    assert missing.metadata["closest_match"]["line"] == 2 and "Closest candidate starts at line 2" in missing.output
    assert target.read_bytes() == b"same\r\nexpected value\r\nsame\r\n"


@pytest.mark.parametrize(
    ("tool", "arguments"),
    [
        (EditFileTool(), {"path": "sample.txt", "edits": [{"old_text": "sa\x02fe", "new_text": "good"}]}),
        (EditFileTool(), {"path": "sample.txt", "edits": [{"old_text": "safe", "new_text": "bad\x0b"}]}),
        (WriteFileTool(), {"path": "sample.txt", "content": "bad\x1b"}),
        (
            ApplyPatchTool(),
            {"patch": "*** Begin Patch\n*** Update File: sample.txt\n@@\n-safe\n+bad\x12\n*** End Patch"},
        ),
        (ApplyUnifiedDiffTool(), {"patch": "--- a/sample.txt\n+++ b/sample.txt\n@@ -1 +1 @@\n-safe\n+bad\x03\n"}),
    ],
)
def test_mutation_tools_reject_malformed_control_characters_before_writing(tmp_path: Path, tool, arguments: dict):
    target = tmp_path / "sample.txt"
    target.write_text("safe\n")
    with pytest.raises(ToolArgumentError, match=r"control character U\+00(?:02|0B|1B|12|03).+corrupted Unicode escape"):
        execute(tool, arguments, context(tmp_path))
    assert target.read_text() == "safe\n"


def test_edit_preserves_real_unicode_format_characters_and_allowed_whitespace(tmp_path: Path):
    target = tmp_path / "unicode.txt"
    target.write_text("alpha\u200bbeta\r\nword\u2060join\told\r\n")
    assert execute(
        EditFileTool(),
        {
            "path": target.name,
            "edits": [{"old_text": "word\u2060join\told\n", "new_text": "word\u2060join\tnew\n"}],
        },
        context(tmp_path),
    ).success
    assert target.read_bytes() == "alpha\u200bbeta\r\nword\u2060join\tnew\r\n".encode()


def test_apply_patch_preserves_real_invisible_unicode(tmp_path: Path):
    target = tmp_path / "unicode.txt"
    target.write_text("alpha\u200bbeta\nword\u2060join\n")
    patch = "*** Begin Patch\n*** Update File: unicode.txt\n@@\n-alpha\u200bbeta\n+alpha\u200bgamma\n*** End Patch"
    assert execute(ApplyPatchTool(), {"patch": patch}, context(tmp_path)).success
    assert target.read_text() == "alpha\u200bgamma\nword\u2060join\n"


def test_write_defaults_to_overwrite_with_optional_create_only_and_no_change(tmp_path: Path):
    tool = WriteFileTool()
    args = {"path": "nested/new.txt", "content": "original\n"}
    assert execute(tool, args, context(tmp_path)).success
    assert not execute(tool, args | {"content": "replacement", "overwrite": False}, context(tmp_path)).success
    assert (tmp_path / args["path"]).read_text() == "original\n"
    result = execute(tool, args, context(tmp_path))
    assert result.success and result.metadata["changed_files"] == []
    (tmp_path / args["path"]).chmod(0o751)
    assert execute(tool, args | {"content": "replacement"}, context(tmp_path)).success
    assert stat.S_IMODE((tmp_path / args["path"]).stat().st_mode) == 0o751
    assert (tmp_path / args["path"]).read_bytes() == b"replacement"
    result = execute(tool, args | {"content": "final", "overwrite": True}, context(tmp_path))
    assert result.success and "-replacement\n" in result.output and "+final\n" in result.output
    assert "\\ No newline at end of file" in result.output


def test_workspace_boundaries_binary_and_missing_files(tmp_path: Path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("keep")
    (workspace / "link").symlink_to(tmp_path, target_is_directory=True)
    (workspace / "direct").symlink_to(outside)
    (workspace / "binary").write_bytes(b"\x00\x01")
    for name in ["link/outside.txt", "direct", "binary", "."]:
        assert not execute(
            WriteFileTool(), {"path": name, "content": "bad", "overwrite": True}, context(workspace)
        ).success
    assert outside.read_text() == "keep"
    assert not execute(
        EditFileTool(), {"path": "missing", "edits": [{"old_text": "x", "new_text": "y"}]}, context(workspace)
    ).success
    with pytest.raises(ToolArgumentError):
        execute(WriteFileTool(), {"path": "../outside.txt", "content": "bad"}, context(workspace))
    with pytest.raises(ToolArgumentError):
        execute(EditFileTool(), {"path": "missing", "edits": [{"old_text": "", "new_text": "y"}]}, context(workspace))


def test_concurrent_edits_do_not_overwrite_each_other(tmp_path: Path):
    (tmp_path / "sample").write_text("alpha\nbeta\n")
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(
            pool.map(
                lambda word: execute(
                    EditFileTool(),
                    {
                        "path": "sample",
                        "edits": [{"old_text": word, "new_text": word.upper()}],
                    },
                    context(tmp_path),
                ),
                ["alpha", "beta"],
            )
        )
    assert all(result.success for result in results)
    assert (tmp_path / "sample").read_text() == "ALPHA\nBETA\n"


def test_patch_documented_example_and_multifile_failure_without_git(tmp_path: Path):
    patch = (
        ApplyUnifiedDiffArguments.model_fields["patch"]
        .description.split("Example:\n", 1)[1]
        .split("\nUse workspace-relative", 1)[0]
    )
    (tmp_path / "file.py").write_text("old\nunchanged\n")
    # Use the schema's literal diff, including its required unchanged context line.
    assert execute(ApplyUnifiedDiffTool(), {"patch": patch}, context(tmp_path)).success
    assert (tmp_path / "file.py").read_text() == "new\nunchanged\n"
    failed = execute(
        ApplyUnifiedDiffTool(),
        {
            "patch": patch.replace("-old", "-new").replace("+new", "+next")
            + "--- a/missing\n+++ b/missing\n@@ -1,2 +1,2 @@\n-nope\n+changed\n context\n"
        },
        context(tmp_path),
    )
    assert not failed.success and "changed_files" not in failed.metadata
    assert (tmp_path / "file.py").read_text() == "new\nunchanged\n"
    assert {"edit_file", "write_file"} <= set(get_tools().names)


def test_edit_preserves_untouched_mixed_line_endings_and_shell_literals(tmp_path: Path):
    target = tmp_path / "mixed.txt"
    target.write_bytes(b"first\r\nsecond\nthird\r")
    assert execute(
        EditFileTool(),
        {
            "path": target.name,
            "edits": [
                {"old_text": "second", "new_text": "$(touch injected) `echo bad`"},
            ],
        },
        context(tmp_path),
    ).success
    assert target.read_bytes() == b"first\r\n$(touch injected) `echo bad`\nthird\r"
    assert not (tmp_path / "injected").exists()


@pytest.mark.parametrize(
    ("source", "old_text", "new_text", "expected"),
    [
        (b"keep\nold\r\nline\n", "old\r\nline", "new\r\nline", b"keep\nnew\r\nline\n"),
        (b"keep\nold\r\nline\n", "old\nline", "new\nline", b"keep\nnew\r\nline\n"),
        (b"keep\r\nold\nline\r\n", "old\nline", "new\nline", b"keep\r\nnew\nline\r\n"),
    ],
)
def test_edit_replacement_uses_explicit_or_matched_line_endings(tmp_path: Path, source, old_text, new_text, expected):
    target = tmp_path / "mixed.txt"
    target.write_bytes(source)
    assert execute(
        EditFileTool(),
        {"path": target.name, "edits": [{"old_text": old_text, "new_text": new_text}]},
        context(tmp_path),
    ).success
    assert target.read_bytes() == expected


def test_patch_creates_and_deletes_without_git(tmp_path: Path):
    (tmp_path / "old.txt").write_text("old\n")
    result = execute(
        ApplyUnifiedDiffTool(),
        {
            "patch": "--- a/old.txt\n+++ /dev/null\n@@ -1 +0,0 @@\n-old\n"
            "--- /dev/null\n+++ b/new.txt\n@@ -0,0 +1 @@\n+new\n"
        },
        context(tmp_path),
    )
    assert result.success and set(result.metadata["changed_files"]) == {"old.txt", "new.txt"}
    assert not (tmp_path / "old.txt").exists() and (tmp_path / "new.txt").read_text() == "new\n"
