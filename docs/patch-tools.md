# Patch tools

`apply_patch` now accepts the Codex patch language. The previous Git-backed
unified-diff tool is named `apply_unified_diff`, including its Python classes
`ApplyUnifiedDiffTool` and `ApplyUnifiedDiffArguments`.

The default `litecode.yaml` enables `apply_patch`. To use the previous executor,
add `- type: apply_unified_diff` to the YAML `tools` list. This list selects the
entire tool set; it is not an additive override. Existing integrations emitting
`---`/`+++` diffs must select the renamed tool rather than send those diffs to
`apply_patch`.

```text
*** Begin Patch
*** Update File: src/example.py
@@ def example():
-    return 1
+    return 2
*** Add File: notes.txt
+Implemented example.
*** End Patch
```

## Upstream compatibility

The Python implementation is adapted from OpenAI Codex revision
`7a08c5f6271e818d832eb9061dac935936e2b539`. Source and attribution are recorded in
`third_party/codex/NOTICE`, together with the upstream Apache-2.0 license.

Supported behavior includes Add, Delete, Update, Move, multiple files and chunks,
optional `@@` context anchors, `*** End of File`, padded patch boundaries,
lenient EOF heredoc wrappers, and an incremental streaming parser. Matching
follows upstream source order: exact, trailing-whitespace, surrounding-whitespace,
then Unicode-punctuation normalization. It selects the first match at each
strictness level, rather than requiring uniqueness like `edit_file`.

By default, updates preserve unchanged line endings, inherit replaced lines'
terminators, and preserve the original final-newline state. Additional inserted
lines use the replaced region's first terminator or the preceding line's
terminator, falling back to the first existing terminator. Empty/new files use LF.
Set `preserve_line_endings: false` on the tool to retain the previous compatibility
policy: new lines use the first existing terminator and updates receive a final
newline. This option does not change the patch grammar or matching algorithm.
Context lines preserve their
original text even when fuzzy matching was required. Add and Move overwrite
existing destinations, matching upstream behavior.

All patch syntax is parsed before execution. Chunks within an Update are computed
before that file is written. File operations execute sequentially: a later failure
leaves earlier operations applied. This is not an atomic multi-file transaction.
`changed_files` reports completed file writes/deletions, including both endpoints
of a move. `delta_exact=false` means a failed write or interrupted process makes
the filesystem delta uncertain; inspect the workspace before retrying.

## Integration boundaries

The tool uses litecode's JSON argument schema and executes a shipped Python
implementation inside the configured environment; the target needs Python 3,
not Git or a checkout of litecode. It retains workspace-relative paths and rejects
symlink paths. These restrictions intentionally differ from Codex's standalone
executable, which can accept absolute paths and follow symlinks.

Environment-ID preambles are accepted by the parser, but do not select remote
execution targets. Codex's Rust server integration, shell-command interception,
and streaming UI are not reproduced; the incremental parser is available to
Python integrations. Filesystem failures can have platform-specific diagnostic
wording.

## Verification

`tests/tools/fixtures/codex_patch` contains all 25 upstream scenario directories
at the pinned revision. Tests compare complete output trees, including raw bytes
and directories, rather than accepting a successful exit code as sufficient.
Additional tests cover matching strictness, streaming boundaries and snapshots,
invalid syntax, workspace boundaries, mixed line endings, reported partial
changes, and integration with the agent, benchmark worker and macOS sandbox.
The pinned scenarios run with `preserve_line_endings: false`; separate tests cover
the default preservation policy. Offline replays of the original two failing
benchmark patches are not counted as new model evaluations.
