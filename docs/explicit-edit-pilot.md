# Explicit Edit pilot

Run the pinned 24-task local comparison with:

```sh
litecode-extra edit-bench --source downloads/explicit-edit-benchmark --output benchmark-results/explicit-edit-new-run
```

The source checkout must be revision `88cc7743e4fe99f57e3d1e9a4650288982540975`
of https://github.com/alexshpunt/explicit-edit-benchmark. Node with TypeScript
stripping support is required to import its generator and verifier. The integration
uses the upstream functions directly and does not run publishing commands.

`--dry-run` exports the fixed task manifest and configuration without model calls.
`--model`, `--workers`, `--timeout`, `--max-calls`, `--max-tokens`, and `--cost-limit`
control the run. Use a new output directory for every run; no cache is reused.
Repeat `--task <fixed-task-id>` to rerun selected tasks; `run.json` records the
selection, and targeted results are not a new 24-task score.

## Protocol

The 24 IDs are fixed before execution in `explicit_edit.py`: all 21 task families,
plus CRLF, no-final-newline and quoted-literal cases, balanced at 12 plain and
12 Unicode tasks. This is a deliberately broad pilot, not a random sample or an
official leaderboard observation. It includes a high-workload multi-file case.

Each task runs once with `apply_patch` and once with `apply_unified_diff`, with
alternating dispatch order. Both configurations share the model and limits, system
prompt, `search_code` and `read_file`. No Bash, write_file or edit_file tool
is offered. Automatic memory compaction is disabled. The original task prompt is
unchanged; its permission to use Bash does not add a Bash tool to this controlled
experiment. The run measures the patch interface and executor together.

Every trial has a fresh workspace, without Git or a task-file artifact. Expected
files stay outside the agent sandbox. The upstream `compareExplicitFiles` verifier
checks the workspace immediately after the first editing tool invocation, before
the model can make another request, and once again at the end. No grade or expected
content is fed back to the model. The first snapshot therefore measures one editing
invocation, not an entire multi-call batch. Internal tool errors and rereads may
still trigger repairs within the same session and budget.

Final exact-byte matching and clean agent termination are separate facts: consult
exit status, return code and timeout alongside the grade. A file-correct trial may
still have spent its remaining budget reading or failed to end cleanly. Missing
provider usage stays unknown rather than becoming zero.

## Artifacts

- `manifest.json`: original inputs, prompts, expected files and fixture hashes.
- `run.json`: common configuration and local protocol.
- `<tool>/<task>/worker.json`: the exact worker request, outside the sandbox.
- `<tool>/<task>/agent.traj.json`: model and tool history.
- `<tool>/<task>/first-edit.json`: hidden first-edit grade.
- `<tool>/<task>/result.json`: final grade, tool failures and execution metrics.
- `summary.json`: cumulative totals for both tools.
- `timing.json`: whole-run wall time; per-trial times are summed separately.

Interpret by task and failure category before making performance claims. A single
pilot has no repeated trials, so report counts rather than stable expected gains.
Current `apply_patch` defaults preserve local line endings and the existing EOF
newline state. Historical runs used the previous policy; their scores remain
unchanged. Matching still chooses the first source-ordered match. Do not relax
byte verification or combine runs with different tool policies.

`--infra-failure-limit` defaults to 3 consecutive request-blocked trials (0 disables).
On reaching the limit, queued trials are cancelled and `interruption.json` marks
the run incomplete. Active workers check that marker before further requests or
retries; an in-flight HTTP request may still take until its timeout to return.
This is a request-failure heuristic, not proof of a provider-wide outage. It does
not stop the batch merely because an edit or byte comparison failed.

Trajectories record `model_requests` for LiteLLM Chat/Responses attempts, including
query/attempt numbers, duration, outcome and available HTTP status. Secret values
and request bodies are omitted. `Answered` means the answer turn ended;
`verification_status: unverified` does not establish task correctness. Final byte
grade and clean termination remain separate summary fields.
