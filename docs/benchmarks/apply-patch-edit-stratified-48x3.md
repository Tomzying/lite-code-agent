# `apply_patch` vs `edit_file`: Stratified 48-task × 3-trial Benchmark

Local controlled comparison on the stratified 48-task subset (`STRATIFIED_48_TASK_IDS` in `src/litecode_agent/run/benchmarks/explicit_edit.py`) derived from the pinned Explicit Edit source (`88cc7743e4fe99f57e3d1e9a4650288982540975`).

Each arm ran **48 tasks × 3 independent repetitions (144 trials)** under identical limits, offering only `read_file`, `search_code`, and its assigned editing tool (`apply_patch` or `edit_file`), graded with **byte-exact workspace matching**.

## Summary Results

| Metric | `apply_patch` | `edit_file` | Delta |
| --- | ---: | ---: | ---: |
| Tasks / Trials | 48 / 144 | 48 / 144 | — |
| Final Byte-Exact Pass | **133 / 144 (92.4%)** | 131 / 144 (91.0%) | +1.4 pp |
| **First-Edit-Turn Pass Rate (all trials)** | **122 / 144 (84.7%)** | 104 / 144 (72.2%) | **+12.5 pp** |
| First-Edit-Turn Pass Rate (attempted) | **122 / 142 (85.9%)** | 104 / 142 (73.2%) | +12.7 pp |
| **Total Editing Tool Calls** | **170** (1.18 / trial) | 426 (2.96 / trial) | **-60.1%** |
| **Failed Editing Tool Calls** | **14** | 53 | **-73.6%** |
| Total Model Calls | 665 | 682 | -2.5% |
| Timeouts | 1 | 1 | — |
| Execution Errors | 0 | 1 | — |

## Stratified Task Categories (48 Tasks)

- **Single-edit controls (12 tasks)**: language edits, unique anchors, regex/quote/CRLF/no-final-newline edge cases.
- **Same-file multi-hunk edits (12 tasks)**: multi-region selection, deletion, insertion, block move/copy.
- **Multi-file & cross-file edits (12 tasks)**: 10–30 file distinct edits and cross-file block moves.
- **Format preservation & Unicode boundaries (12 tasks)**: NBSP, zero-width characters, non-breaking hyphen, decomposed Unicode, tabs, CRLF, and no-final-newline preservation.

> Note: This is a local single-tool controlled evaluation rather than an official leaderboard submission.
