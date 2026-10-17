# `apply_patch` versus `edit_file`: 8-task pilot results

Run on 2026-10-16 using the pinned Explicit Edit source at
`88cc7743e4fe99f57e3d1e9a4650288982540975`. This is a local adaptation,
not an official leaderboard submission or a comparison of complete agents.
The same litecode agent and `gpt-6-sol` ChatGPT profile handled eight fixed
tasks with each editor, three fresh repetitions per task and editor (48 trials).
Each trial offered only `read_file`, `search_code`, and its assigned editor;
there was no Bash, other editing tool, memory, or evaluator feedback. Limits
were 240 seconds, 24 model calls, and 16,384 output tokens per trial, with four
concurrent workers. The final result uses byte-exact workspace grading.

| Task | `apply_patch` final | `edit_file` final | Editing calls, patch / edit | First-edit-turn passes, patch / edit |
| --- | ---: | ---: | ---: | ---: |
| `literal-1-crlf-plain` | 3/3 | 0/3 | 3 / 14 | 3 / 0 |
| `unique-1000-plain` | 3/3 | 3/3 | 3 / 3 | 3 / 3 |
| `select-subset-10-plain` | 3/3 | 3/3 | 3 / 3 | 3 / 3 |
| `insert-subset-10-plain` | 3/3 | 3/3 | 3 / 3 | 3 / 3 |
| `distinct-edits-1-plain` | 3/3 | 3/3 | 3 / 3 | 3 / 3 |
| `distinct-edits-10-plain` | 3/3 | 3/3 | 3 / 30 | 3 / 3 |
| `distinct-edits-10-unicode` | 3/3 | 3/3 | 5 / 40 | 2 / 0 |
| `move-between-10-plain` | 3/3 | 3/3 | 3 / 6 | 3 / 2 |
| **Total** | **24/24** | **21/24** | **26 / 102** | **23/24 / 17/24** |

The clearest demonstrated advantage is cross-file batching. On the ten-file
plain task, `apply_patch` needed one editing call per trial versus ten for
`edit_file`, while both passed 3/3. Both also used four model calls per trial:
fewer tool invocations did **not** reduce model round trips there. The same-file
controls had equal editing-call counts. The ten-file Unicode task required
recovery from wrong invisible characters in both arms; patch made two failed
editing calls versus ten for edit, and both ultimately passed 3/3.

The three final failures were all `edit_file` runs on the CRLF control. Its
current implementation normalizes replacement text to LF and then uses the
file's first line ending for every inserted line. That mixed-line-ending file
starts with LF, so replacing `old\r\nline` with `new\r\nline` wrote `new\nline`.
This exposes an `edit_file` byte-preservation defect; it is **not** evidence
that patch syntax generally increases correctness. Excluding this control,
both arms passed 21/21. A deterministic replay of the patch on the mixed-line
fixture produced `keep\nnew\r\nlast\n` with the default
`preserve_line_endings=True`, and `keep\nnew\nlast\n` with the compatibility
setting `False`. These replays are excluded from the 48 model trials.

After this run, `edit_file` was changed to write exact-match replacement text
literally while retaining line-ending-insensitive fallback matching. Replaying
the original failed model call against a fresh copy of the CRLF task now passes
the byte-exact check. The table above remains the **pre-fix** result; a new
model run is needed to measure the changed tool's end-to-end score.

Across all trials, model calls were 119 for patch and 134 for edit; the
ten-file plain task contributed no model-call difference. The median paired
wall-time difference (edit minus patch) was 1.7 seconds. Four-way concurrency,
eight selected tasks, one model, and three repetitions make this a screening
result, not a reliable speed or general accuracy estimate. ChatGPT-plan cost
was unavailable. One `edit_file` trial lacked complete token usage, so no
all-trial token comparison is reported. The first-edit-turn checkpoint grades
after every editing call in the first assistant response, giving multi-call
`edit_file` responses a fair chance to finish a batch.

The complete run is in
[`benchmark-results/apply-patch-vs-edit-gpt6-sol-pilot-20261016-run1`](../../benchmark-results/apply-patch-vs-edit-gpt6-sol-pilot-20261016-run1/):
`run.json`, `manifest.json`, `summary.json`, and per-trial `worker.json`,
`result.json`, `first-edit-turn.json`, and `agent.traj.json`. All 48 trial
configurations and observed tool calls were audited against the assigned tool
set. Run with:

```bash
.venv/bin/litecode-extra edit-bench \
  --source downloads/explicit-edit-benchmark \
  --output benchmark-results/apply-patch-vs-edit-gpt6-sol-pilot-20261016-run1 \
  --comparison edit --repetitions 3 \
  --model-config src/litecode_agent/config/chatgpt.yaml \
  --workers 4 --timeout 240 --max-calls 24 --max-tokens 16384
```
