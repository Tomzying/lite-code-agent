# `apply_patch` versus `edit_file`: small pilot protocol

This pilot tests whether one cross-file patch improves editing efficiency without
reducing byte-exact correctness. It compares two tools inside the same litecode
agent. It is not a comparison of complete Pi or Claude Code agents, and its
results must not be presented as an official Explicit Edit leaderboard score.

## Fixed sample and hypothesis

Use the pinned Explicit Edit generator at
`88cc7743e4fe99f57e3d1e9a4650288982540975`. Select these eight IDs before
running either tool:

| Stratum | Task IDs | Purpose |
| --- | --- | --- |
| Simple controls | `literal-1-crlf-plain`, `unique-1000-plain` | Detect regressions on a single unique replacement and line endings. |
| Same-file batch | `select-subset-10-plain`, `insert-subset-10-plain` | Test three separate edits where `edit_file` can batch replacements. |
| File-count scaling | `distinct-edits-1-plain`, `distinct-edits-10-plain`, `distinct-edits-10-unicode` | Isolate the cost of moving from one to ten edited files; repeat at ten files with Unicode. |
| Cross-file move | `move-between-10-plain` | Test a coordinated deletion and insertion in two files. |

The main hypothesis is that `apply_patch` reduces editing-tool calls as the
number of edited files increases. Model turns, input/output tokens and elapsed
time may or may not fall, because one model response can contain several tool
calls. A quality claim additionally requires no loss in final byte-exact
success. Same-file tasks are controls, not presumed patch wins.

## Paired run

Run each task with `apply_patch` and `edit_file` in separate fresh workspaces,
three repetitions per tool: **8 tasks × 2 tools × 3 repetitions = 48 trials**.
Alternate tool dispatch order per task and repetition. Use one pinned model and
profile, the same neutral system and task prompts, `search_code` and `read_file`,
and only the assigned editing tool. Disable Bash, `write_file`, the other editor,
memory and external evaluator feedback. Use the same timeout and model-turn
limit for both arms; choose a limit that gives the ten-file `edit_file` arm room
to finish. Cap concurrency to avoid provider throttling and record the model
identity, source revision, tool descriptions, limits and fixture hashes.

The primary result is **final byte-exact workspace success**, including all
untouched files. Report paired outcomes by task and stratum, including failures
and infrastructure errors. Secondary measures are editing-tool calls, model
turns, tokens, elapsed time, failed edits, successful recovery and unexpected
file/byte changes. Treat missing usage as unknown, never zero. Report median
per-task deltas and all three repetitions rather than claiming significance
from eight tasks.

The current `first-edit.json` checkpoint is after the first *individual tool
call* and is biased toward the cross-file tool. Replace it for this comparison
with a checkpoint after all editing calls in the first assistant response have
finished. Keep individual-call counts separately. Final correctness remains
the primary endpoint.

This experiment measures **litecode's deployed JSON-wrapped Python patch tool**,
not Codex's freeform/Lark tool integration or Codex as an agent. Record the
`preserve_line_endings` setting. Litecode defaults to preserving replaced-line
terminators and the original final-newline state; this can alter byte-exact
scores on CRLF and no-final-newline tasks independently of cross-file batching.
Report the CRLF control separately. Use deterministic patches on line-ending
fixtures under both `preserve_line_endings` settings as a sensitivity check,
without adding those offline replays to the model-run score.

## Interpretation and implementation

Evidence for a useful patch advantage requires the ten-file and cross-file
tasks to retain byte-exact success while reducing tool calls. A stronger
resume claim requires a reproducible reduction in model turns, tokens or time,
without worse results on simple controls. If only tool calls fall, describe the
benefit narrowly as cross-file batching. If either tool is more accurate in a
stratum, report that tradeoff. Treat the 48 trials as a screening pilot; expand
the sample before making a general performance claim.

The runner now selects these upstream IDs, accepts `edit_file` as an arm, keeps
repetitions in distinct trial directories, and reports both individual-call and
first-edit-turn checkpoints. The completed pilot and its limitations are in
[`apply-patch-edit-pilot-results.md`](apply-patch-edit-pilot-results.md).
