# Multi-harness Python evaluation

This is a **custom agent-loop comparison**, not a reproduction of Aider's official leaderboard protocol.

## Dataset

Source: https://github.com/exercism/python (MIT license, preserved in the download).
Pinned commit: `be41e19ae2a8242c1c03a2a16b802da20f41081b`, dated 2024-06-27.
The snapshot contains 133 Python practice exercises. It is an Aider-style Python corpus;
we do not claim its exercise revisions match the original 2023 Aider run exactly.
`manifest.json` contains task IDs and SHA-256 hashes for every solution stub, instruction and test.
Reference: https://aider.chat/docs/benchmarks.html

The full snapshot is already in `downloads/exercism-python`. To download again to a fresh directory:

```sh
litecode-extra harness-bench download --output downloads/exercism-python-fresh
```

## Prepare and run

Activate the project virtual environment, then set `DEEPSEEK_API_KEY` through your usual environment
configuration. Do not put credential values into benchmark YAML files. Aider has been installed
in the independent `downloads/aider-env` environment; Pi must be on PATH.

```sh
litecode-extra harness-bench run --config src/litecode_agent/config/benchmarks/harnesses.yaml --dry-run
litecode-extra harness-bench run --config src/litecode_agent/config/benchmarks/harnesses.yaml
litecode-extra harness-bench report benchmark-results/deepseek-v4-pro-compare
```

The example runs the same 10 explicit exercises with the local litecode, Pi and mini SWE-agent. `workers: 0` starts all 30 harness/task cells concurrently; a positive value limits concurrency. For all 133 exercises, clear `task_ids` and set `limit: 133` (399 concurrent cells with workers zero). Provider rate limits and local resources still limit throughput.

The mini adapter loads `source_path` directly from the local checkout and preserves its default text-command loop. Its commands use Seatbelt, with its original completion-marker handling. Each workspace is initialized as a Git repository so litecode patches work. The supplied config writes to a new output directory, preserving previous scores. Nonzero harness process exits are recorded as infrastructure errors and are not retried as coding failures.
Edit `harnesses` to select only the harnesses you want; each name identifies a separate variant, so
several litecode configurations can be compared in the same run. Relative paths resolve against
the YAML file, not the launch directory. Change `output` when changing configuration.
`--dry-run` validates the dataset/configuration and writes a fixed run plan, with no model calls.
Re-running the same plan skips finished cells and restarts incomplete cells from clean stubs.

## Protocol and isolation

- Each harness/task starts with its own workspace and the identical solution stubs and prompt.
- The default allows two **controller rounds**. Each round starts a new harness process; code edits
  persist into round two, and the prompt adds at most 50 lines of independent test failure feedback.
  Internal tool/model calls vary by harness. This is not a two-model-call Aider leaderboard run.
- Only implementation files and `TASK.md` are supplied. Original tests/examples remain outside the
  workspace. Grading copies only permitted implementation files into a fresh private directory and
  evaluates the original tests. Standard `unittest.skip(...)` exercise decorators are removed.
- macOS Seatbelt isolates both external harnesses and execution of generated code. Grading has
  no network; external harness processes have network for model APIs. There is no unsandboxed fallback.
  The litecode controller worker runs trusted project code; its agent tools use SandboxEnvironment.
- This first version is macOS-only. Docker/Linux support is not claimed. Docker is not needed on macOS.
- `task_timeout_seconds` is shared across controller rounds; the independent final test also has a
  bounded timeout. `max_calls` and `cost_limit` apply to litecode; they do not pretend to impose an
  equivalent monetary/model-call cap on all external harnesses. Time and round limits are shared.
- Each round is scored independently. Passing requires a successful test process, at least one test,
  and no skipped, failing or errored tests. Agent self-reports do not determine the grade.

## Other command-line harnesses

```yaml
harnesses:
  - name: my-agent
    kind: command
    argv: [my-agent, --task-file, '{{ prompt_file }}', --model, '{{ model }}']
    model_name: deepseek-v4-pro
    env:
      CUSTOM_API_KEY: ${DEEPSEEK_API_KEY}
    read_paths: []
```

Supported Jinja placeholders: `prompt`, `prompt_file`, `workspace`, `metrics_file`, `model`.
Arguments are quoted as an argv vector; they are not interpolated into arbitrary shell code.
An external wrapper may write a JSON object to `metrics_file` with `input_tokens`, `output_tokens`,
`reasoning_tokens`, `cache_read_tokens`, `cache_write_tokens`, `model_calls`, `cost_usd` and `source`.
Omit unknown measurements or set them to null. Additional runtime read paths should be narrow;
never grant the dataset, evaluation output root, user home or credential directories.

## Results and cost

Each cell saves harness stdout/stderr, test output, per-round scores, native usage metadata and final code.
Litecode also saves its complete trajectory. `summary.json` compares pass rate, first-round passes,
reported tokens, time and cost per successful task. `results.csv` supplies task-level paired outcomes.
Missing token/cost counters are **null**, not zero. The example Pi model uses explicitly configured
DeepSeek peak-price estimates (2026-10-14); actual off-peak billing can be lower. Check current rates
and your API bill instead of treating harness cost counters as identical billing implementations. Reasoning is a subset of output, not added twice.
Aider uses its native counters; Pi aggregates final assistant `message_end` usage only, avoiding
stream/event duplicates. Cost figures are harness/provider estimates, not an authoritative invoice.
Keep model snapshot, provider endpoint and reasoning parameters aligned when comparing results.

The initial downloaded/install smoke checks make no paid model requests. Launching `run` without
`--dry-run` does invoke models and incurs API charges.
