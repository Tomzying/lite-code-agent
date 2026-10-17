import shutil
from pathlib import Path

import pytest

from litecode_agent.tools.apply_patch import ApplyPatchTool
from litecode_agent.tools.codex_patch import PatchError, StreamingPatchParser, parse_patch, seek_sequence
from tests.tools.test_specialized_tools import context, execute

FIXTURES = Path(__file__).parent / "fixtures/codex_patch"


def snapshot(root: Path) -> dict:
    return {str(path.relative_to(root)): path.read_bytes() if path.is_file() else None for path in root.rglob("*")}


@pytest.mark.parametrize(("scenario",), [(path,) for path in sorted(FIXTURES.iterdir()) if path.is_dir()])  # noqa: PT006
def test_upstream_scenario_file_trees(scenario: Path, tmp_path: Path):
    if (scenario / "input").is_dir():
        shutil.copytree(scenario / "input", tmp_path, dirs_exist_ok=True)
    result = execute(ApplyPatchTool(preserve_line_endings=False), {"patch": (scenario / "patch.txt").read_text()}, context(tmp_path))
    assert snapshot(tmp_path) == snapshot(scenario / "expected"), result.output
    if any(label in scenario.name for label in ("rejects", "requires_existing", "failure_after", "_fails")):
        assert not result.success
    else:
        assert result.success, result.output
    if "failure_after_partial" in scenario.name:
        assert result.metadata["changed_files"] == ["created.txt"] and result.metadata["delta_exact"]


@pytest.mark.parametrize(
    ("source", "pattern", "start", "eof", "expected"),
    [
        (["foo", "bar", "baz"], ["bar", "baz"], 0, False, 1),
        (["foo  ", "bar\t"], ["foo", "bar"], 0, False, 0),
        ([" foo ", " bar"], ["foo", "bar"], 0, False, 0),
        (["x"], ["x", "y"], 0, False, None),
        (["a", "a"], ["a"], 1, False, 1),
        (["a", "b", "a"], ["a"], 0, True, 2),
        (["a", "b"], ["a"], 0, True, None),
        (["smart “quote”—x"], ['smart "quote"-x'], 0, False, 0),
        (["a"], [], 1, False, 1),
    ],
)
def test_upstream_ordered_matching(source, pattern, start, eof, expected):
    assert seek_sequence(source, pattern, start, eof) == expected


@pytest.mark.parametrize(("wrapper",), [("{}",), ("<<EOF\n{}\nEOF",), ("<<'EOF'\n{}\nEOF",), ('<<"EOF"\n{}\nEOF',)])  # noqa: PT006
def test_parser_wrappers_and_streamed_chunk_boundaries(wrapper):
    patch = "*** Begin Patch\n*** Environment ID: local\n*** Add File: a\n+hello\n*** Update File: b\n@@ anchor\n old\n-x\n+y\n*** End of File\n*** End Patch"
    assert parse_patch(wrapper.format(patch)) == parse_patch(patch)
    for width in (1, 2, 11, len(patch)):
        parser = StreamingPatchParser()
        for offset in range(0, len(patch), width):
            parser.push_delta(patch[offset : offset + width])
        assert parser.finish() == parse_patch(patch)
        assert parser.environment_id == "local"


@pytest.mark.parametrize(
    ("body",),  # noqa: PT006
    [
        ("*** Update File: a",),
        ("*** Update File: a\n@@",),
        ("*** Update File: a\n@@\n@@",),
        ("*** Add File: a\nhello",),
        ("*** Environment ID: a\n*** Environment ID: b",),
        ("*** Environment ID:",),
    ],
)
def test_parser_rejects_invalid_input_before_any_write(body, tmp_path):
    patch = f"*** Begin Patch\n{body}\n*** End Patch"
    with pytest.raises(PatchError):
        parse_patch(patch)
    result = execute(ApplyPatchTool(), {"patch": patch}, context(tmp_path))
    assert not result.success and result.metadata["protocol_error"] and result.error
    assert snapshot(tmp_path) == {}


def test_workspace_policy_partial_failure_and_rename_metadata(tmp_path):
    outside = tmp_path.parent / (tmp_path.name + "-outside")
    outside.write_text("keep")
    (tmp_path / "link").symlink_to(outside)
    for path in (str(outside), "../" + outside.name, "link"):
        result = execute(
            ApplyPatchTool(),
            {"patch": f"*** Begin Patch\n*** Add File: {path}\n+bad\n*** End Patch"},
            context(tmp_path),
        )
        assert not result.success and result.metadata["changed_files"] == []
        assert outside.read_text() == "keep"
    (tmp_path / "old").write_bytes(b"context\r\nold\nunchanged\r")
    result = execute(
        ApplyPatchTool(),
        {
            "patch": "*** Begin Patch\n*** Update File: old\n*** Move to: nested/new\n@@\n context\n-old\n+new\n unchanged\n*** End Patch"
        },
        context(tmp_path),
    )
    assert result.success and not (tmp_path / "old").exists()
    assert (tmp_path / "nested/new").read_bytes() == b"context\r\nnew\nunchanged\r"
    assert result.metadata["changed_files"] == ["nested/new", "old"]
    assert "M nested/new" in result.output and "__LITECODE_PATCH_RESULT__" not in result.output
    assert "__LITECODE_PATCH_RESULT__" not in result.raw_output


def test_streaming_snapshots_and_literal_marker_context():
    parser = StreamingPatchParser()
    first = parser.push_delta("*** Begin Patch\n*** Add File: a\n+first\n+sec")
    assert first[0].contents == "first\n"
    parser.push_delta("ond\n*** End Patch")
    assert parser.finish()[0].contents == "first\nsecond\n" and first[0].contents == "first\n"
    patch = "*** Begin Patch\n*** Update File: a\n@@\n-old\n+new\n *** Update File: b\n@@\n-x\n+y\n*** End Patch"
    hunks = parse_patch(patch)
    assert len(hunks) == 1 and len(hunks[0].chunks) == 2
    assert hunks[0].chunks[0].old == ["old", "*** Update File: b"]
    assert hunks[0].chunks[0].context_indices == [(1, 1)]
    assert parse_patch("*** Begin Patch\r\n*** Update File: a\r\n@@\r\n-old\r\r\n+new\r\n*** End Patch")[0].chunks[
        0
    ].old == ["old"]


def test_schema_example_and_source_ordered_duplicate_matches(tmp_path):
    from litecode_agent.tools.apply_patch import ApplyPatchArguments

    patch = ApplyPatchArguments.model_fields["patch"].description.split("\n", 1)[1]
    (tmp_path / "app.py").write_bytes(b"def main():\r\n    old()\r\n")
    assert execute(ApplyPatchTool(), {"patch": patch}, context(tmp_path)).success
    assert (tmp_path / "app.py").read_bytes() == b"def main():\r\n    new()\r\n"
    (tmp_path / "twice").write_text("old\nold\n")
    result = execute(
        ApplyPatchTool(),
        {"patch": "*** Begin Patch\n*** Update File: twice\n@@\n-old\n+first\n@@\n-old\n+second\n*** End Patch"},
        context(tmp_path),
    )
    assert result.success and (tmp_path / "twice").read_text() == "first\nsecond\n"


def test_failed_update_does_not_write_earlier_chunks(tmp_path):
    (tmp_path / "source").write_text("old\nunchanged\n")
    result = execute(
        ApplyPatchTool(),
        {"patch": "*** Begin Patch\n*** Update File: source\n@@\n-old\n+new\n@@\n-missing\n+changed\n*** End Patch"},
        context(tmp_path),
    )
    assert not result.success and result.metadata["changed_files"] == []
    assert result.metadata["delta_exact"] and (tmp_path / "source").read_text() == "old\nunchanged\n"
