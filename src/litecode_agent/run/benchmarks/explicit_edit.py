"""Local Explicit Edit pilot using the pinned upstream generator and byte verifier."""

import hashlib
import json
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from pathlib import Path

import typer

from litecode_agent.config import get_config_from_spec
from litecode_agent.run.benchmarks.exercism_data import write_json
from litecode_agent.run.benchmarks.multiharness import Harness, run_harness

app = typer.Typer(add_completion=False)
SOURCE_COMMIT = "88cc7743e4fe99f57e3d1e9a4650288982540975"
TASK_IDS = (
    "language-replace-10-python-plain",
    "language-select-10-typescript-unicode",
    "language-insert-1-json-plain",
    "unique-1000-unicode",
    "replace-all-10-plain",
    "multi-file-10-plain",
    "select-one-100-unicode",
    "select-subset-10-plain",
    "delete-subset-10-unicode",
    "insert-subset-10-plain",
    "distinct-edits-10-unicode",
    "literal-1-regex-plain",
    "unicode-fix-1-minus-unicode",
    "replace-block-100-plain",
    "delete-block-10-unicode",
    "move-block-10-plain",
    "copy-block-10-unicode",
    "copy-within-10-plain",
    "move-between-10-unicode",
    "insert-block-100-plain",
    "insert-payload-10-unicode",
    "literal-1-crlf-unicode",
    "literal-1-no-final-newline-plain",
    "literal-1-quotes-unicode",
)
PATCH_EDIT_TASK_IDS = (
    "literal-1-crlf-plain",
    "unique-1000-plain",
    "select-subset-10-plain",
    "insert-subset-10-plain",
    "distinct-edits-1-plain",
    "distinct-edits-10-plain",
    "distinct-edits-10-unicode",
    "move-between-10-plain",
)
STRATIFIED_48_TASK_IDS = (
    # Single-edit controls
    "language-replace-10-python-plain",
    "language-select-10-typescript-unicode",
    "language-insert-1-json-plain",
    "unique-1000-plain",
    "unique-1000-unicode",
    "replace-all-10-plain",
    "replace-all-10-unicode",
    "select-one-100-unicode",
    "literal-1-regex-plain",
    "literal-1-quotes-unicode",
    "literal-1-crlf-plain",
    "literal-1-no-final-newline-unicode",
    # Same-file multi-hunk edits
    "select-subset-10-plain",
    "delete-subset-10-plain",
    "insert-subset-10-plain",
    "select-subset-10-unicode",
    "delete-subset-10-unicode",
    "insert-subset-10-unicode",
    "replace-block-100-plain",
    "delete-block-100-plain",
    "move-block-100-plain",
    "copy-block-100-plain",
    "insert-block-100-plain",
    "insert-payload-100-plain",
    # Multi-file and cross-file edits
    "multi-file-10-plain",
    "multi-file-10-unicode",
    "distinct-edits-1-plain",
    "distinct-edits-10-plain",
    "distinct-edits-30-plain",
    "distinct-edits-1-unicode",
    "distinct-edits-10-unicode",
    "distinct-edits-30-unicode",
    "move-between-10-plain",
    "move-between-100-plain",
    "move-between-10-unicode",
    "move-between-100-unicode",
    # Format-preservation and move/copy boundaries
    "unicode-fix-1-nbsp-unicode",
    "unicode-fix-1-zero-width-unicode",
    "unicode-fix-1-nonbreaking-hyphen-unicode",
    "unicode-fix-1-decomposed-unicode",
    "literal-1-tabs-plain",
    "literal-1-tabs-unicode",
    "literal-1-crlf-unicode",
    "literal-1-no-final-newline-plain",
    "move-block-10-unicode",
    "copy-block-10-unicode",
    "copy-within-10-plain",
    "copy-within-10-unicode",
)
TASK_SETS = {
    "original-24": TASK_IDS,
    "pilot-8": PATCH_EDIT_TASK_IDS,
    "stratified-48": STRATIFIED_48_TASK_IDS,
}
EDIT_TOOLS = {"apply_patch", "apply_unified_diff", "edit_file"}
SYSTEM = (
    "You make precise mechanical file edits. Follow the user's request using only the supplied tools. "
    "Read the relevant current file regions, make the requested edits and review them. "
    "Preserve all unrelated bytes. No bug investigation, tests, dependency installation or Git is needed. "
    "When finished, answer briefly. If a tool fails, inspect the error and current state before retrying."
)


@dataclass
class PilotConfig:
    source: str
    output: str
    model: str = "deepseek/deepseek-v4-pro"
    workers: int = 6
    timeout: int = 180
    max_calls: int = 12
    cost_limit: float = 0.15
    max_tokens: int = 32768
    model_config: dict = field(default_factory=dict)
    infra_failure_limit: int = 3
    repetitions: int = 1


def export_tasks(source: Path, output: Path, ids: tuple[str, ...] = TASK_IDS) -> dict:
    revision = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    if revision != SOURCE_COMMIT:
        raise ValueError(f"Expected upstream {SOURCE_COMMIT}, got {revision}")
    subprocess.run(
        ["git", "-C", str(source), "diff", "--exit-code", "HEAD", "--", "src"], check=True, capture_output=True
    )
    script = (
        "const {explicitEditTasks}=await import(process.argv[1]);"
        "const all=explicitEditTasks();const ids=JSON.parse(process.argv[2]);"
        "console.log(JSON.stringify({total:all.length,tasks:ids.map(id=>{"
        "const t=all.find(t=>t.id===id);if(!t)throw Error(id);return t;})}));"
    )
    exported = json.loads(
        subprocess.check_output(
            [
                "node",
                "--experimental-strip-types",
                "--input-type=module",
                "-e",
                script,
                (source / "src/suites/explicit-edit/fixtures.ts").as_uri(),
                json.dumps(ids),
            ],
            text=True,
        )
    )
    manifest = {
        "benchmark": "explicit-edit-local-pilot",
        "source_url": "https://github.com/alexshpunt/explicit-edit-benchmark",
        "source_commit": revision,
        "upstream_tasks": exported["total"],
        "selection_rule": (
            "One task from each of 21 families plus CRLF, no-final-newline and quoted-literal cases; "
            "12 plain/12 Unicode. Chosen before model runs."
            if ids == TASK_IDS
            else "Eight pre-registered patch-vs-edit tasks: simple, same-file batch, file-count scaling and cross-file move."
            if ids == PATCH_EDIT_TASK_IDS
            else "Explicit task IDs selected from the pinned upstream fixture."
        ),
        "selection_sha256": hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
        "tasks": exported["tasks"],
    }
    write_json(output, manifest)
    return manifest


def grade_exact(workspace: Path, evaluation: dict) -> dict:
    script = (
        "import{readFile}from'node:fs/promises';"
        "const{compareExplicitFiles}=await import(process.argv[1]);"
        "console.log(JSON.stringify(await compareExplicitFiles(process.argv[2],"
        "JSON.parse(await readFile(process.argv[3],'utf8')))));"
    )
    report = json.loads(
        subprocess.check_output(
            [
                "node",
                "--experimental-strip-types",
                "--input-type=module",
                "-e",
                script,
                (Path(evaluation["source"]) / "src/suites/explicit-edit/files.ts").as_uri(),
                str(workspace),
                evaluation["expected"],
            ],
            text=True,
        )
    )
    return {"passed": report.pop("exactMatch"), **report}


def trial(config: PilotConfig, task: dict, tool: str, repetition: int = 1) -> dict:
    directory = Path(config.output) / tool / task["id"]
    if config.repetitions > 1:
        directory /= f"rep-{repetition}"
    directory.mkdir(parents=True, exist_ok=False)
    workspace = directory / "workspace"
    workspace.mkdir()
    for name, contents in task["input"].items():
        target = workspace / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(contents.encode("utf-8"))
    expected = directory / "expected.json"
    write_json(expected, task["expected"])
    evaluation = {
        "source": config.source,
        "expected": str(expected),
        "tool": tool,
        "stop_file": str(Path(config.output) / "interruption.json"),
    }
    harness = Harness(
        name=tool,
        kind="litecode",
        model=config.model_config
        | {
            "model_name": config.model,
            "max_output_tokens": config.max_tokens,
            "model_kwargs": {
                key: value
                for key, value in config.model_config.get("model_kwargs", {}).items()
                if key not in {"max_tokens", "max_completion_tokens", "max_output_tokens"}
            },
        },
        max_calls=config.max_calls,
        cost_limit=config.cost_limit,
        config={
            "tools": [{"type": name} for name in ("search_code", "read_file", tool)],
            "agent": {"system_template": SYSTEM, "instance_template": "{{task}}", "memory": {"enabled": False}},
        },
    )
    execution = run_harness(
        harness,
        workspace,
        directory,
        task["prompt"],
        list(task["input"]),
        config.timeout,
        prompt_file_in_workspace=False,
        exact_grade=evaluation,
    )
    grade = grade_exact(workspace, evaluation)
    trajectory_path = directory / "agent.traj.json"
    trajectory = json.loads(trajectory_path.read_text()) if trajectory_path.is_file() else {}
    observations = [m for m in trajectory.get("messages", []) if m.get("extra", {}).get("tool_name") == tool]
    first = directory / "first-edit.json"
    first_turn = directory / "first-edit-turn.json"
    result = {
        "task": task["id"],
        "category": task["category"],
        "variant": task["variant"],
        "fixture_sha256": task["fixtureSha256"],
        "tool": tool,
        "repetition": repetition,
        "execution": execution,
        "grade": grade,
        "first_edit": json.loads(first.read_text()) if first.is_file() else None,
        "first_edit_turn": json.loads(first_turn.read_text()) if first_turn.is_file() else None,
        "edit_calls": len(observations),
        "edit_failures": sum(m["extra"].get("returncode", 0) != 0 for m in observations),
    }
    write_json(directory / "result.json", result)
    return result


def summarize(output: Path) -> dict:
    results = [json.loads(path.read_text()) for path in sorted(output.rglob("result.json"))]
    summary = {}
    for tool in sorted({row["tool"] for row in results}):
        rows = [row for row in results if row["tool"] == tool]
        values = {
            "tasks": len({row["task"] for row in rows}),
            "trials": len(rows),
            "passed": sum(row["grade"]["passed"] for row in rows),
            "passed_and_finished": sum(
                row["grade"]["passed"]
                and row["execution"]["returncode"] == 0
                and row["execution"]["metrics"].get("exit_status") in {"Answered", "Submitted"}
                for row in rows
            ),
            "passed_first_edit": sum(bool(row["first_edit"] and row["first_edit"]["passed"]) for row in rows),
            "passed_first_edit_turn": sum(
                bool(row["first_edit_turn"] and row["first_edit_turn"]["passed"]) for row in rows
            ),
            "first_edit_turn_attempts": sum(row["first_edit_turn"] is not None for row in rows),
            "edit_calls": sum(row["edit_calls"] for row in rows),
            "edit_failures": sum(row["edit_failures"] for row in rows),
            "timed_out": sum(
                row["execution"]["timed_out"]
                or row["execution"]["metrics"].get("exit_status") in {"TimeExceeded", "Timeout"}
                for row in rows
            ),
            "seconds_sum": sum(row["execution"]["seconds"] for row in rows),
            "incomplete_usage_trials": sum(
                not row["execution"]["metrics"].get("usage_complete", False) for row in rows
            ),
            "request_blocked_trials": sum(request_blocked(row) for row in rows),
            "execution_errors": sum(row["execution"]["returncode"] != 0 for row in rows),
        }
        values["first_edit_turn_rate"] = (
            values["passed_first_edit_turn"] / values["first_edit_turn_attempts"]
            if values["first_edit_turn_attempts"]
            else None
        )
        values["first_edit_turn_rate_all_trials"] = values["passed_first_edit_turn"] / len(rows)
        values["edit_calls_per_trial"] = values["edit_calls"] / len(rows)
        for key in (
            "input_tokens",
            "output_tokens",
            "reasoning_tokens",
            "cache_read_tokens",
            "model_calls",
            "cost_usd",
        ):
            data = [row["execution"]["metrics"].get(key) for row in rows]
            values[key] = sum(data) if all(value is not None for value in data) else None
        values["cost_per_success_usd"] = (
            values["cost_usd"] / values["passed"] if values["cost_usd"] is not None and values["passed"] else None
        )
        summary[tool] = values
    write_json(output / "summary.json", summary)
    return summary


def request_blocked(result: dict) -> bool:
    metrics = result["execution"]["metrics"]
    return metrics.get("exit_status") in {
        "Timeout",
        "AuthenticationError",
        "PermissionDeniedError",
        "RateLimitError",
        "ServiceUnavailableError",
        "APIConnectionError",
        "APIError",
    } or (
        not result["edit_calls"]
        and not metrics.get("usage_complete", False)
        and (result["execution"]["timed_out"] or metrics.get("exit_status") == "TimeExceeded")
    )


@app.command()
def run(
    source: Path = typer.Option(Path("downloads/explicit-edit-benchmark")),
    output: Path | None = typer.Option(None),
    model: str | None = typer.Option(None),
    model_config: Path | None = typer.Option(
        None, help="YAML model profile; credentials must use environment references."
    ),
    model_timeout: int | None = typer.Option(None, min=1, help="Seconds allowed for each model response."),
    workers: int = typer.Option(6, min=1),
    timeout: int = typer.Option(180, min=1),
    max_calls: int = typer.Option(12, min=1),
    cost_limit: float = typer.Option(0.15, min=0.001),
    max_tokens: int = typer.Option(32768, min=1),
    comparison: str = typer.Option(
        "unified", help="Legacy preset: unified or edit; --task-set and --tool override its defaults."
    ),
    task_set: str | None = typer.Option(None, help="Task sample: original-24, pilot-8 or stratified-48."),
    tools: list[str] | None = typer.Option(None, "--tool", help="Editing tool to compare; repeat for more."),
    repetitions: int = typer.Option(1, min=1),
    task_ids: list[str] | None = typer.Option(
        None, "--task", help="Select a named task; repeat for more. Edit comparison accepts IDs from fixed task sets."
    ),
    dry_run: bool = typer.Option(False, "--dry-run"),
    infra_failure_limit: int = typer.Option(
        3, min=0, help="Stop queued trials after consecutive request failures; 0 disables."
    ),
):
    if comparison not in {"unified", "edit"}:
        raise typer.BadParameter("--comparison must be unified or edit")
    if task_set is not None and task_set not in TASK_SETS:
        raise typer.BadParameter("--task-set must be original-24, pilot-8 or stratified-48")
    selected_task_set = task_set or ("original-24" if comparison == "unified" else "pilot-8")
    available_ids = (
        set(TASK_SETS[task_set])
        if task_set
        else set().union(*TASK_SETS.values())
    )
    if task_ids and (len(set(task_ids)) != len(task_ids) or set(task_ids) - available_ids):
        raise typer.BadParameter("--task must use distinct IDs from the selected task sets")
    fixed_ids = (
        TASK_IDS if comparison == "unified" and task_set is None else tuple(task_ids or TASK_SETS[selected_task_set])
    )
    tool_names = tuple(
        tools or (("apply_patch", "apply_unified_diff") if comparison == "unified" else ("apply_patch", "edit_file"))
    )
    if len(set(tool_names)) != len(tool_names) or set(tool_names) - EDIT_TOOLS:
        raise typer.BadParameter("--tool must use distinct editing tools: apply_patch, apply_unified_diff, edit_file")
    custom = task_set is not None or bool(tools)
    output = (
        output
        or Path("benchmark-results")
        / f"explicit-edit-{'custom' if custom else comparison}-{time.strftime('%Y%m%d-%H%M%S')}"
    ).resolve()
    if output.exists():
        raise typer.BadParameter("Use a new output directory; pilot trials are never silently cached or overwritten")
    profile = get_config_from_spec(model_config).get("model", {}) if model_config else {}
    if not dry_run and profile.get("api_key_env") and not os.environ.get(profile["api_key_env"]):
        raise typer.BadParameter(f"Set {profile['api_key_env']} before running the benchmark")
    if model_timeout is not None:
        profile["model_kwargs"] = profile.get("model_kwargs", {}) | {"timeout": model_timeout}
    model = model or profile.get("model_name", "deepseek/deepseek-v4-pro")
    Harness(name="validate", kind="litecode", model=profile | {"model_name": model})
    output.mkdir(parents=True)
    config = PilotConfig(
        str(source.resolve()),
        str(output),
        model,
        workers,
        timeout,
        max_calls,
        cost_limit,
        max_tokens,
        profile,
        infra_failure_limit,
        repetitions,
    )
    manifest = export_tasks(source.resolve(), output / "manifest.json", fixed_ids)
    selected = [(index, task) for index, task in enumerate(manifest["tasks"]) if not task_ids or task["id"] in task_ids]
    write_json(
        output / "run.json",
        asdict(config)
        | {
            "system_prompt": SYSTEM,
            "protocol": "local adaptation; fresh session per task, tool and repetition; no evaluator feedback; first-edit and first-edit-turn snapshots",
            "comparison": "custom" if custom else comparison,
            "comparison_preset": comparison,
            "task_set": selected_task_set,
            "tools": list(tool_names),
            "selected_tasks": [task["id"] for _, task in selected],
            "tools_per_trial": ["search_code", "read_file", "one assigned editing tool"],
        },
    )
    typer.echo(
        f"{len(selected)} tasks × {len(tool_names)} tools × {repetitions} repetitions; model={model}; workers={workers}; output={output}"
    )
    if dry_run:
        return
    jobs = [
        (task, tool, repetition)
        for index, task in selected
        for repetition in range(1, repetitions + 1)
        for tool in (tool_names if (index + repetition) % 2 else tool_names[::-1])
    ]
    started = time.monotonic()
    consecutive_failures = 0
    stopped = False
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(trial, config, task, tool, repetition) for task, tool, repetition in jobs]
        for future in as_completed(futures):
            if future.cancelled():
                continue
            result = future.result()
            typer.echo(
                f"{result['tool']}/{result['task']}/rep-{result['repetition']}: {'PASS' if result['grade']['passed'] else 'FAIL'}"
            )
            summarize(output)
            consecutive_failures = consecutive_failures + 1 if request_blocked(result) else 0
            if not stopped and infra_failure_limit and consecutive_failures >= infra_failure_limit:
                stopped = True
                cancelled = sum(future.cancel() for future in futures)
                write_json(
                    output / "interruption.json",
                    {
                        "status": "stopped_after_request_failures",
                        "cancelled_trials": cancelled,
                        "valid_as_complete_run": False,
                        "reason": "Repeated request failures; running trials may finish.",
                    },
                )
                typer.echo(
                    f"Stopping queued trials after repeated request failures; cancelled {cancelled}. Running trials will finish."
                )
    summary = summarize(output)
    write_json(output / "timing.json", {"wall_seconds": time.monotonic() - started})
    typer.echo(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    app()
