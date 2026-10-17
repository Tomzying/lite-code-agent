import pytest

from litecode_agent.tools.apply_patch import ApplyPatchTool
from litecode_agent.tools.read_file import ReadFileTool
from tests.tools.test_specialized_tools import context, execute


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        (b"keep\nold\r\nlast\n", b"keep\nnew\r\nlast\n"),
        (b"keep\r\nold\nlast\r", b"keep\r\nnew\nlast\r"),
        (b"keep\nold", b"keep\nnew"),
        (b"old", b"new"),
    ],
)
def test_default_updates_preserve_local_and_final_line_endings(tmp_path, source, expected):
    (tmp_path / "a").write_bytes(source)
    result = execute(
        ApplyPatchTool(),
        {"patch": "*** Begin Patch\n*** Update File: a\n@@\n-old\n+new\n*** End Patch"},
        context(tmp_path),
    )
    assert result.success and result.metadata["preserve_line_endings"]
    assert (tmp_path / "a").read_bytes() == expected


def test_append_to_unterminated_file_and_compatibility_mode(tmp_path):
    (tmp_path / "a").write_bytes(b"old")
    patch = "*** Begin Patch\n*** Update File: a\n@@\n old\n+added\n*** End Patch"
    assert execute(ApplyPatchTool(), {"patch": patch}, context(tmp_path)).success
    assert (tmp_path / "a").read_bytes() == b"old\nadded"
    (tmp_path / "a").write_bytes(b"old")
    assert execute(ApplyPatchTool(preserve_line_endings=False), {"patch": patch}, context(tmp_path)).success
    assert (tmp_path / "a").read_bytes() == b"old\nadded\n"


def test_numeric_header_diagnostic_does_not_rewrite_or_reject_literal_anchors(tmp_path):
    (tmp_path / "a").write_text("old\n")
    patch = "*** Begin Patch\n*** Update File: a\n@@ -1,1 +1,1 @@\n-old\n+new\n*** End Patch"
    result = execute(ApplyPatchTool(), {"patch": patch}, context(tmp_path))
    assert not result.success and "numeric hunk header" in result.output
    assert result.metadata["changed_files"] == [] and (tmp_path / "a").read_text() == "old\n"
    (tmp_path / "a").write_text("-1,1 +1,1 @@\nold\n")
    assert execute(ApplyPatchTool(), {"patch": patch}, context(tmp_path)).success
    assert (tmp_path / "a").read_text() == "-1,1 +1,1 @@\nnew\n"


def test_reader_reports_byte_metadata_without_exposing_its_envelope(tmp_path):
    (tmp_path / "a").write_bytes(b"first\nsecond\r\nlast")
    result = execute(ReadFileTool(), {"path": "a", "start_line": 2, "end_line": 3}, context(tmp_path))
    assert result.success and "second" in result.output and "last" in result.output and "first" not in result.output
    assert result.metadata["line_endings"] == "mixed" and not result.metadata["ends_with_newline"]
    assert result.metadata["line_ending_counts"] == {"LF": 1, "CRLF": 1, "CR": 0}
    assert result.metadata["byte_count"] == len(b"first\nsecond\r\nlast")
    assert "__LITECODE_FILE_INFO__" not in result.output
    assert "__LITECODE_FILE_INFO__" not in result.raw_output
