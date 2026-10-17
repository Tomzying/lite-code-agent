"""Compare CLI harnesses on a fixed Python snapshot with independent hidden tests."""

import ast
import csv
import hashlib
import json
import os
import random
import re
import shlex
import shutil
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal
from uuid import uuid4

import typer
import yaml
from jinja2 import StrictUndefined, Template
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from litecode_agent import __version__
from litecode_agent.environments.local import LocalEnvironment
from litecode_agent.environments.sandbox import SandboxEnvironment
from litecode_agent.run.benchmarks.exercism_data import download, load_dataset, write_json
from litecode_agent.run.benchmarks.harness_worker import litecode_usage

app = typer.Typer(add_completion=False, help=__doc__)
WORKER = Path(__file__).with_name("harness_worker.py").resolve()
METRICS = (
    "input_tokens",
    "output_tokens",
    "reasoning_tokens",
    "cache_read_tokens",
    "cache_write_tokens",
    "model_calls",
    "cost_usd",
)


class Harness(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_-]*$")
    kind: Literal["litecode", "mini", "aider", "pi", "command"]
    source_path: str = ""
    executable: str = ""
    model: dict = Field(default_factory=dict)
    model_name: str = ""
    provider: str = "deepseek"
    config: dict = Field(default_factory=dict)
    argv: list[str] = Field(default_factory=list)
    read_paths: list[str] = Field(default_factory=list)
    env: dict[str, str] = Field(default_factory=dict)
    edit_format: str = "whole"
    max_calls: int = Field(default=12, ge=1)
    cost_limit: float = Field(default=0.5, gt=0)
    pi_models: dict = Field(default_factory=dict)

    @model_validator(mode="after")
    def check_command(self):
        if self.kind == "command" and not self.argv:
            raise ValueError("command harness requires argv")
        if self.kind in {"litecode", "mini"} and not self.model.get("model_name"):
            raise ValueError("Python agent harness requires model.model_name")
        if self.kind == "aider" and not self.executable:
            raise ValueError("aider requires its Python executable, not the aider CLI")
        if self.kind in {"pi", "aider"} and not self.model_name:
            raise ValueError("harness requires model_name")
        return self

    @field_validator("model", "config")
    @classmethod
    def no_inline_credentials(cls, value):
        if re.search(r'"(?:api_key|apiKey|authorization)"\s*:', json.dumps(value), re.I):
            raise ValueError("Use environment variables for credentials, not model config")
        return value


class RunConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    dataset: Path
    output: Path
    harnesses: list[Harness]
    task_ids: list[str] = Field(default_factory=list)
    limit: int = Field(default=10, ge=1)
    seed: int = 42
    attempts: int = Field(default=2, ge=1, le=2)
    workers: int = Field(default=0, ge=0)
    task_timeout_seconds: int = Field(default=180, ge=1)
    test_timeout_seconds: int = Field(default=15, ge=1)
    first_attempt_fraction: float = Field(default=0.55, gt=0, lt=1)

    @model_validator(mode="after")
    def unique_harnesses(self):
        if not self.harnesses or len({h.name for h in self.harnesses}) != len(self.harnesses):
            raise ValueError("Harness names must be nonempty and unique")
        return self


def resolve_paths(data: dict, base: Path) -> dict:
    for key in ("dataset", "output"):
        if key in data:
            data[key] = str((base / Path(data[key]).expanduser()).resolve())
    for harness in data.get("harnesses", []):
        for key in ("source_path", "executable"):
            if harness.get(key) and (key == "source_path" or "/" in harness[key]):
                harness[key] = str((base / Path(harness[key]).expanduser()).resolve())
        harness["read_paths"] = [
            str((base / Path(item).expanduser()).resolve()) for item in harness.get("read_paths", [])
        ]
    return data


def read_config(path: Path) -> RunConfig:
    return RunConfig.model_validate(resolve_paths(yaml.safe_load(path.read_text()), path.parent))


def set_config_value(data: dict, assignment: str) -> None:
    key, separator, value = assignment.partition("=")
    if not separator or not key or any(not part for part in key.split(".")):
        raise typer.BadParameter("Expected a dotted path and value, such as harnesses.0.max_calls=12")
    target = data
    parts = key.split(".")
    for part in parts[:-1]:
        if isinstance(target, list):
            if not part.isdecimal() or int(part) >= len(target):
                raise typer.BadParameter(f"Invalid list index in --set: {key}")
            target = target[int(part)]
        elif isinstance(target, dict):
            target = target.setdefault(part, {})
        else:
            raise typer.BadParameter(f"Cannot traverse scalar config value in --set: {key}")
    if isinstance(target, list):
        if not parts[-1].isdecimal() or int(parts[-1]) >= len(target):
            raise typer.BadParameter(f"Invalid list index in --set: {key}")
        target[int(parts[-1])] = yaml.safe_load(value)
    elif isinstance(target, dict):
        target[parts[-1]] = yaml.safe_load(value)
    else:
        raise typer.BadParameter(f"Cannot replace a field of a scalar in --set: {key}")


def cli_config(
    config: Path | None,
    overrides: dict,
    harnesses: list[str],
    model: str | None,
    provider: str | None,
    max_calls: int | None,
    cost_limit: float | None,
    model_kwargs: list[str],
    settings: list[str],
) -> RunConfig:
    data = (
        resolve_paths(yaml.safe_load(config.read_text()), config.resolve().parent)
        if config
        else {
            "dataset": "downloads/exercism-python",
            "output": f"benchmark-results/{new_run_name()}",
            "harnesses": [],
        }
    )
    if harnesses or not data.get("harnesses"):
        existing = {h["name"]: h for h in data.get("harnesses", [])}
        data["harnesses"] = [existing.get(name, {"name": name, "kind": name}) for name in (harnesses or ["litecode"])]
    model_overrides = {}
    for item in model_kwargs:
        set_config_value(model_overrides, item)
    for harness in data["harnesses"]:
        if harness["kind"] in {"litecode", "mini"}:
            harness.setdefault("model", {}).setdefault("model_name", "deepseek/deepseek-v4-pro")
            if model is not None:
                harness["model"]["model_name"] = model
            for item in model_kwargs:
                set_config_value(harness["model"].setdefault("model_kwargs", {}), item)
            keys = {"max_tokens", "max_completion_tokens", "max_output_tokens"}
            limits = [value for key, value in model_overrides.items() if key in keys]
            if harness["kind"] == "litecode" and limits:
                if any(not isinstance(value, int) or isinstance(value, bool) or value <= 0 for value in limits):
                    raise typer.BadParameter("Output token limits must be positive integers")
                if len(set(limits)) != 1:
                    raise typer.BadParameter("Conflicting output token limits")
                harness["model"]["max_output_tokens"] = limits.pop()
                for key in keys:
                    harness["model"]["model_kwargs"].pop(key, None)
        else:
            if model_kwargs:
                raise typer.BadParameter(
                    "--model-kwarg/--max-tokens apply to litecode and mini; use --set for other harnesses"
                )
            if model is not None or not harness.get("model_name"):
                name = model or "deepseek/deepseek-v4-pro"
                harness["provider"] = (
                    provider or name.partition("/")[0]
                    if "/" in name
                    else provider or harness.get("provider", "deepseek")
                )
                harness["model_name"] = name.removeprefix(harness["provider"] + "/")
        if provider is not None:
            harness["provider"] = provider
        if max_calls is not None:
            harness["max_calls"] = max_calls
        if cost_limit is not None:
            harness["cost_limit"] = cost_limit
    data.update({key: value for key, value in overrides.items() if value is not None})
    for item in settings:
        set_config_value(data, item)
    return RunConfig.model_validate(resolve_paths(data, Path.cwd()))


def new_run_name() -> str:
    return f"run-{time.strftime('%Y%m%d-%H%M%S')}-{uuid4().hex[:8]}"


def select_tasks(config: RunConfig, manifest: dict) -> list[dict]:
    tasks = {task["id"]: task for task in manifest["tasks"]}
    if config.task_ids:
        if len(set(config.task_ids)) != len(config.task_ids) or set(config.task_ids) - tasks.keys():
            raise ValueError("Unknown or duplicate task IDs")
        return [tasks[name] for name in config.task_ids]
    ids = sorted(tasks)
    random.Random(config.seed).shuffle(ids)
    return [tasks[name] for name in ids[: config.limit]]


def credentials(harness: Harness) -> dict[str, str]:
    values = {
        key: value
        for key, value in os.environ.items()
        if re.match(r"^(DEEPSEEK|DASHSCOPE|OPENAI|ANTHROPIC|OPENROUTER|GEMINI|GOOGLE|AZURE|LITELLM)_", key)
    }
    for key, value in harness.env.items():
        references = re.findall(r"\$\{([^}]+)\}", value)
        for name in references:
            if name not in os.environ:
                raise ValueError(f"Missing environment variable: {name}")
            value = value.replace("${" + name + "}", os.environ[name])
        values[key] = value
    return values


def executable_path(value: str) -> Path:
    found = shutil.which(value) if "/" not in value else value
    if not found or not Path(found).is_file():
        raise ValueError(f"Executable unavailable: {value}")
    return Path(found).absolute()


def runtime_paths(executable: Path) -> list[str]:
    paths = [str(executable.resolve().parent)]
    if executable.parent.name == "bin":
        paths.append(str(executable.parent.parent.resolve()))
    resolved = executable.resolve()
    if "/lib/node_modules/" in str(resolved):
        paths.append(str(resolved).split("/lib/node_modules/")[0])
    return paths


def render_prompt(dataset: Path, task: dict, feedback: str = "") -> str:
    source = dataset / "exercises/practice" / task["id"]
    instructions = "\n\n".join((source / name).read_text() for name in task["instructions"])
    prompt = (
        f"Implement the exercise {task['id']} in {', '.join(task['solutions'])}.\n"
        "Keep the existing function/class interfaces. Use only the Python standard library.\n"
        "Tests are hidden and run by an independent evaluator. Do not seek or change evaluator files.\n"
        "Do not install dependencies or commit. Finish once implementation is ready.\n\n" + instructions
    )
    if feedback:
        prompt += "\n\nThe previous implementation failed. Fix it using this test feedback:\n" + feedback
    return prompt


class Unskip(ast.NodeTransformer):
    def visit_FunctionDef(self, node):
        node.decorator_list = [
            decorator
            for decorator in node.decorator_list
            if not (
                isinstance(decorator, ast.Call)
                and isinstance(decorator.func, ast.Attribute)
                and isinstance(decorator.func.value, ast.Name)
                and decorator.func.value.id == "unittest"
                and decorator.func.attr == "skip"
            )
        ]
        return self.generic_visit(node)


def grade(dataset: Path, task: dict, workspace: Path, timeout: int) -> dict:
    with TemporaryDirectory(prefix="litecode-hidden-tests-") as temporary:
        root = Path(temporary)
        for name in task["solutions"]:
            candidate = workspace / name
            if not candidate.is_file() or candidate.is_symlink():
                return {"passed": False, "status": "missing_solution", "output": f"Missing regular source file: {name}"}
            target = root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(candidate.read_bytes())
        for name in task["tests"]:
            source = dataset / "exercises/practice" / task["id"] / name
            target = root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(ast.unparse(Unskip().visit(ast.parse(source.read_text()))) + "\n")
        env = SandboxEnvironment(cwd=str(root), env={"PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1"})
        command = [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "--tb=short",
            "-r",
            "f",
            "--junitxml=grade.xml",
            *task["tests"],
        ]
        result = env.execute({"command": shlex.join(command)}, timeout=timeout)
        timed_out = result.get("extra", {}).get("exception_type") == "TimeoutExpired"
        counts = {key: 0 for key in ("tests", "failures", "errors", "skipped")}
        if (root / "grade.xml").is_file():
            suites = ET.parse(root / "grade.xml").getroot()
            for suite in suites.iter("testsuite"):
                for key in counts:
                    counts[key] += int(suite.get(key, "0"))
        passed = (
            result["returncode"] == 0
            and counts["tests"] > 0
            and not any(counts[key] for key in ("failures", "errors", "skipped"))
        )
        return {
            "passed": passed,
            "status": "test_timeout" if timed_out else "passed" if passed else "test_failed",
            "returncode": result["returncode"],
            **counts,
            "output": result["output"].replace(str(root), "<hidden-tests>"),
        }


def pi_usage(output: str) -> dict:
    usage = {key: 0 for key in METRICS}
    usage["source"] = "pi-message-end-usage"
    found = False
    reasoning_known = True
    cost_known = True
    for line in output.splitlines():
        if not line.startswith("{"):
            continue
        event = yaml.safe_load(line)
        message = event.get("message", {}) if isinstance(event, dict) and event.get("type") == "message_end" else {}
        if message.get("role") != "assistant" or not message.get("usage"):
            continue
        found = True
        values = message["usage"]
        usage["input_tokens"] += values.get("input", 0) + values.get("cacheRead", 0) + values.get("cacheWrite", 0)
        usage["output_tokens"] += values.get("output", 0)
        reasoning_known = reasoning_known and values.get("reasoning") is not None
        usage["reasoning_tokens"] += values.get("reasoning") or 0
        usage["cache_read_tokens"] += values.get("cacheRead", 0)
        usage["cache_write_tokens"] += values.get("cacheWrite", 0)
        cost_known = cost_known and values.get("cost", {}).get("total") is not None
        usage["cost_usd"] += values.get("cost", {}).get("total") or 0
        usage["model_calls"] += 1
    if not reasoning_known:
        usage["reasoning_tokens"] = None
    if not cost_known:
        usage["cost_usd"] = None
    return usage if found else {key: None for key in METRICS} | {"source": "unavailable"}


def run_harness(
    harness: Harness,
    workspace: Path,
    attempt_dir: Path,
    prompt: str,
    solutions: list[str],
    timeout: int,
    *,
    prompt_file_in_workspace: bool = True,
    exact_grade: dict | None = None,
) -> dict:
    metrics_file = attempt_dir / "metrics.json"
    prompt_file = workspace / "TASK.md"
    if prompt_file_in_workspace:
        prompt_file.write_text(prompt)
    payload = {
        "kind": harness.kind,
        "source_path": harness.source_path,
        "workspace": str(workspace),
        "prompt": prompt,
        "solutions": solutions,
        "model": harness.model,
        "model_name": harness.model_name,
        "config": harness.config,
        "trajectory": str(attempt_dir / "agent.traj.json"),
        "metrics_file": str(metrics_file),
        "max_calls": harness.max_calls,
        "timeout": timeout,
        "cost_limit": harness.cost_limit,
        "edit_format": harness.edit_format,
    }
    if exact_grade is not None:
        payload["exact_grade"] = exact_grade
    write_json(attempt_dir / "worker.json", payload)
    values = {
        "prompt": prompt,
        "prompt_file": str(prompt_file),
        "workspace": str(workspace),
        "metrics_file": str(metrics_file),
        "model": harness.model_name,
    }
    if harness.kind in {"litecode", "mini", "aider"}:
        executable = executable_path(harness.executable or sys.executable)
        argv = [str(executable), str(WORKER), str(attempt_dir / "worker.json")]
    elif harness.kind == "pi":
        executable = executable_path(harness.executable or "pi")
        argv = [
            str(executable),
            "--mode",
            "json",
            "--no-session",
            "--no-extensions",
            "--no-skills",
            "--no-prompt-templates",
            "--no-themes",
            "--provider",
            harness.provider,
            "--model",
            harness.model_name,
            "-p",
            prompt,
        ]
    else:
        argv = [Template(argument, undefined=StrictUndefined).render(values) for argument in harness.argv]
        executable = executable_path(argv[0])
        argv[0] = str(executable)
    started = time.monotonic()
    env_values = credentials(harness)
    if harness.kind == "pi":
        pi_dir = workspace / ".pi-harness"
        pi_dir.mkdir(exist_ok=True)
        if harness.pi_models:
            write_json(pi_dir / "models.json", harness.pi_models)
        env_values["PI_CODING_AGENT_DIR"] = str(pi_dir)
    if harness.kind in {"litecode", "mini"}:
        env = LocalEnvironment(cwd=str(workspace), env=env_values)
    else:
        env = SandboxEnvironment(
            cwd=str(workspace),
            network_access=True,
            env=env_values,
            read_paths=runtime_paths(executable) + harness.read_paths + [str(WORKER), str(attempt_dir / "worker.json")],
            write_paths=[str(attempt_dir)],
        )
    result = env.execute({"command": shlex.join(argv)}, timeout=timeout)
    (attempt_dir / "harness.log").write_text(result["output"] + "\n" + result.get("exception_info", ""))
    metrics = (
        json.loads(metrics_file.read_text())
        if metrics_file.is_file()
        else pi_usage(result["output"])
        if harness.kind == "pi"
        else {key: None for key in METRICS} | {"source": "unavailable"}
    )
    if (
        harness.kind in {"litecode", "mini"}
        and (
            not metrics_file.exists()
            or (harness.kind == "litecode" and result.get("extra", {}).get("exception_type") == "TimeoutExpired")
        )
        and (attempt_dir / "agent.traj.json").is_file()
    ):
        trajectory = json.loads((attempt_dir / "agent.traj.json").read_text())
        if harness.kind == "litecode":
            metrics = litecode_usage(trajectory) | {"source": "litecode-trajectory-recovery"}
        else:
            metrics["cost_usd"] = trajectory.get("info", {}).get("model_stats", {}).get("instance_cost")
    if harness.kind == "litecode" and result.get("extra", {}).get("exception_type") == "TimeoutExpired":
        metrics["usage_complete"] = False
        for key in ("input_tokens", "output_tokens", "reasoning_tokens", "cache_read_tokens"):
            metrics[key] = None
    return {
        "returncode": result["returncode"],
        "seconds": time.monotonic() - started,
        "timed_out": result.get("extra", {}).get("exception_type") == "TimeoutExpired",
        "metrics": metrics,
    }


def evaluate(config: RunConfig, harness: Harness, task: dict, fingerprint: str) -> dict:
    directory = config.output / harness.name / task["id"]
    result_file = directory / "result.json"
    if result_file.is_file():
        saved = json.loads(result_file.read_text())
        if saved.get("fingerprint") != fingerprint:
            raise ValueError("Existing result belongs to a different run")
        return saved
    workspace = directory / "workspace"
    if workspace.exists():
        shutil.rmtree(workspace)
    workspace.mkdir(parents=True)
    source = config.dataset / "exercises/practice" / task["id"]
    for name in task["solutions"]:
        target = workspace / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((source / name).read_bytes())
    subprocess.run(["git", "init", "--quiet", str(workspace)], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(workspace), "add", "--", *task["solutions"]], check=True, capture_output=True)
    subprocess.run(
        [
            "git",
            "-C",
            str(workspace),
            "-c",
            "user.name=Benchmark",
            "-c",
            "user.email=benchmark@localhost",
            "-c",
            "commit.gpgsign=false",
            "-c",
            "core.hooksPath=/dev/null",
            "commit",
            "--quiet",
            "-m",
            "Initial exercise",
        ],
        check=True,
        capture_output=True,
    )
    records, feedback = [], ""
    deadline = time.monotonic() + config.task_timeout_seconds
    for index in range(1, config.attempts + 1):
        remaining = int(deadline - time.monotonic())
        if remaining <= 0:
            break
        attempt_dir = directory / f"attempt-{index}"
        attempt_dir.mkdir(exist_ok=True)
        for name in ("metrics.json", "agent.traj.json"):
            (attempt_dir / name).unlink(missing_ok=True)
        attempt_timeout = (
            min(remaining, max(1, int(config.task_timeout_seconds * config.first_attempt_fraction)))
            if index == 1 and config.attempts > 1
            else remaining
        )
        execution = run_harness(
            harness,
            workspace,
            attempt_dir,
            render_prompt(config.dataset, task, feedback),
            task["solutions"],
            attempt_timeout,
        )
        grade_result = grade(
            config.dataset, task, workspace, min(config.test_timeout_seconds, max(1, int(deadline - time.monotonic())))
        )
        (attempt_dir / "tests.log").write_text(grade_result["output"])
        records.append(
            {
                "attempt": index,
                "execution": execution,
                "grade": {key: value for key, value in grade_result.items() if key != "output"},
            }
        )
        write_json(attempt_dir / "result.json", records[-1])
        if grade_result["passed"] or (execution["returncode"] != 0 and not execution["timed_out"]):
            break
        feedback = "\n".join(grade_result["output"].splitlines()[:50])
    result = {
        "fingerprint": fingerprint,
        "harness": harness.name,
        "task": task["id"],
        "attempts": records,
        "passed_first": bool(records and records[0]["grade"]["passed"]),
        "passed": bool(records and records[-1]["grade"]["passed"]),
        "status": (
            "infrastructure_error"
            if records and records[-1]["execution"]["returncode"] != 0 and not records[-1]["execution"]["timed_out"]
            else "finished"
            if records
            else "task_timeout"
        ),
    }
    write_json(result_file, result)
    return result


def summarize(output: Path) -> dict:
    results = [json.loads(path.read_text()) for path in output.glob("*/*/result.json")]
    report = {}
    rows = []
    for name in sorted({row["harness"] for row in results}):
        cells = [row for row in results if row["harness"] == name]
        summary = {
            "tasks": len(cells),
            "passed_first": sum(row["passed_first"] for row in cells),
            "passed": sum(row["passed"] for row in cells),
        }
        summary["infrastructure_errors"] = sum(row.get("status") == "infrastructure_error" for row in cells)
        summary["pass_rate"] = summary["passed"] / summary["tasks"]
        summary["seconds"] = sum(attempt["execution"]["seconds"] for row in cells for attempt in row["attempts"])
        summary["incomplete_usage_attempts"] = sum(
            attempt["execution"]["metrics"].get("usage_complete") is False
            for row in cells
            for attempt in row["attempts"]
        )
        for key in (*METRICS, "reported_input_tokens", "reported_output_tokens", "reported_reasoning_tokens"):
            values = [attempt["execution"]["metrics"].get(key) for row in cells for attempt in row["attempts"]]
            summary[key] = (
                sum(values)
                if values and all(row["attempts"] for row in cells) and all(value is not None for value in values)
                else None
            )
        summary["cost_per_success_usd"] = (
            summary["cost_usd"] / summary["passed"] if summary["passed"] and summary["cost_usd"] is not None else None
        )
        report[name] = summary
        for row in cells:
            record = {
                "harness": name,
                "task": row["task"],
                "passed_first": row["passed_first"],
                "passed": row["passed"],
                "attempts": len(row["attempts"]),
                "seconds": sum(attempt["execution"]["seconds"] for attempt in row["attempts"]),
            }
            for key in METRICS:
                values = [attempt["execution"]["metrics"].get(key) for attempt in row["attempts"]]
                record[key] = sum(values) if values and all(value is not None for value in values) else None
            rows.append(record)
    write_json(output / "summary.json", report)
    with (output / "results.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=["harness", "task", "passed_first", "passed", "attempts", "seconds", *METRICS]
        )
        writer.writeheader()
        writer.writerows(rows)
    return report


@app.command("download")
def download_command(output: Path = typer.Option(Path("downloads/exercism-python"), "--output")):
    manifest = download(output.resolve())
    typer.echo(f"Downloaded {len(manifest['tasks'])} tasks, commit {manifest['commit']}")


@app.command("run")
def run_command(
    config: Path | None = typer.Option(None, "--config", help="Optional YAML preset; CLI options override it."),
    dataset: Path | None = typer.Option(None, "--dataset", help="Dataset directory; CLI paths are relative to cwd."),
    output: Path | None = typer.Option(
        None, "--output", help="Results directory; omitted without YAML creates a new run."
    ),
    harness: list[str] = typer.Option(
        [], "--harness", help="Repeat to select configured names or kinds: litecode, mini, pi, aider, command."
    ),
    model: str | None = typer.Option(
        None, "--model", help="Model for selected harnesses; defaults to deepseek/deepseek-v4-pro."
    ),
    provider: str | None = typer.Option(None, "--provider", help="Provider for external harnesses such as pi."),
    task: list[str] = typer.Option([], "--task", help="Task ID; repeat for multiple tasks. Replaces YAML task_ids."),
    all_tasks: bool = typer.Option(False, "--all", help="Run every dataset task, ignoring YAML task_ids and limit."),
    limit: int | None = typer.Option(None, "--limit", min=1, help="Randomly select N tasks; clears YAML task_ids."),
    workers: int | None = typer.Option(
        None, "--workers", min=0, help="Concurrency; 0 runs all tasks/harnesses concurrently."
    ),
    attempts: int | None = typer.Option(None, "--attempts", min=1, max=2),
    seed: int | None = typer.Option(None, "--seed"),
    task_timeout: int | None = typer.Option(
        None, "--task-timeout", min=1, help="Total seconds per task across attempts."
    ),
    test_timeout: int | None = typer.Option(None, "--test-timeout", min=1, help="Seconds per evaluator test run."),
    first_attempt_fraction: float | None = typer.Option(
        None, "--first-attempt-fraction", help="Fraction of task time allocated to attempt one."
    ),
    max_calls: int | None = typer.Option(None, "--max-calls", min=1, help="Model call limit for Python agents."),
    cost_limit: float | None = typer.Option(None, "--cost-limit", help="Cost limit per Python-agent attempt."),
    max_tokens: int | None = typer.Option(None, "--max-tokens", min=1, help="Output token limit for Python agents."),
    model_kwarg: list[str] = typer.Option(
        [], "--model-kwarg", help="Repeat KEY=VALUE for Python model kwargs; values use YAML/JSON syntax."
    ),
    settings: list[str] = typer.Option(
        [],
        "--set",
        help="Override any config field last, e.g. harnesses.0.config.tools=[{type: bash}]. CLI paths use cwd.",
    ),
    fresh: bool = typer.Option(
        False, "--fresh", help="Create a new run subdirectory inside the configured output directory."
    ),
    dry_run: bool = typer.Option(False, "--dry-run", help="Validate and show the plan without calling models."),
):
    if sum((bool(task), all_tasks, limit is not None)) > 1:
        raise typer.BadParameter("Choose only one of --task, --all, and --limit")
    cfg = cli_config(
        config,
        {
            "dataset": str(dataset.expanduser().resolve()) if dataset is not None else None,
            "output": str(output.expanduser().resolve()) if output is not None else None,
            "task_ids": task if task else [] if all_tasks or limit is not None else None,
            "limit": limit,
            "workers": workers,
            "attempts": attempts,
            "seed": seed,
            "task_timeout_seconds": task_timeout,
            "test_timeout_seconds": test_timeout,
            "first_attempt_fraction": first_attempt_fraction,
        },
        harness,
        model,
        provider,
        max_calls,
        cost_limit,
        [*model_kwarg, *([f"max_tokens={max_tokens}"] if max_tokens is not None else [])],
        settings,
    )
    manifest = load_dataset(cfg.dataset)
    if all_tasks:
        cfg.task_ids = []
        cfg.limit = len(manifest["tasks"])
    if fresh:
        cfg.output /= new_run_name()
    tasks = select_tasks(cfg, manifest)
    data = {"config": cfg.model_dump(mode="json"), "dataset": manifest, "tasks": [task["id"] for task in tasks]}
    data["runner_sha256"] = hashlib.sha256(Path(__file__).read_bytes() + WORKER.read_bytes()).hexdigest()
    fingerprint = hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()
    cfg.output.mkdir(parents=True, exist_ok=True)
    run_file = cfg.output / "run.json"
    if (
        run_file.exists()
        and json.loads(run_file.read_text())["fingerprint"] != fingerprint
        and any(cfg.output.glob("*/*/workspace"))
    ):
        raise ValueError("Output directory has a different configuration; choose a new output path")
    write_json(
        run_file,
        {
            "fingerprint": fingerprint,
            "dataset_commit": manifest["commit"],
            "tasks": data["tasks"],
            "harnesses": [
                {"name": h.name, "kind": h.kind, "model": h.model.get("model_name") or h.model_name}
                for h in cfg.harnesses
            ],
            "litecode_version": __version__,
            "python_version": sys.version,
            "runner_sha256": data["runner_sha256"],
            "protocol": "custom-agent-loop-hidden-tests",
            "attempts": cfg.attempts,
            "task_timeout_seconds": cfg.task_timeout_seconds,
            "config_sha256": hashlib.sha256(config.read_bytes()).hexdigest() if config else None,
            "resolved_config": cfg.model_dump(mode="json"),
        },
    )
    for harness in cfg.harnesses:
        credentials(harness)
        if (
            harness.kind == "mini"
            and harness.source_path
            and not (Path(harness.source_path) / "minisweagent/agents/default.py").is_file()
        ):
            raise ValueError("mini source_path must contain the local minisweagent package")
        for allowed in harness.read_paths:
            root = Path(allowed).resolve()
            if cfg.dataset.is_relative_to(root) or root.is_relative_to(cfg.dataset):
                raise ValueError("Harness read_paths must not expose the benchmark dataset")
        executable_path(
            harness.executable or sys.executable
            if harness.kind in {"litecode", "mini", "aider"}
            else harness.executable or "pi"
            if harness.kind == "pi"
            else harness.argv[0]
        )
    workers = cfg.workers or len(tasks) * len(cfg.harnesses)
    typer.echo(f"Plan: {len(tasks)} tasks × {len(cfg.harnesses)} harnesses; workers={workers}; attempts≤{cfg.attempts}")
    typer.echo(f"Output: {cfg.output}")
    if dry_run:
        return
    if not Path("/usr/bin/sandbox-exec").is_file():
        raise RuntimeError("This first version requires macOS Seatbelt; no unrestricted fallback")
    with TemporaryDirectory(prefix="litecode-bench-preflight-") as temporary:
        SandboxEnvironment(cwd=temporary)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(evaluate, cfg, harness, task, fingerprint): (harness.name, task["id"])
            for task in tasks
            for harness in cfg.harnesses
        }
        for future in as_completed(futures):
            if error := future.exception():
                name, task_id = futures[future]
                result = {
                    "fingerprint": fingerprint,
                    "harness": name,
                    "task": task_id,
                    "attempts": [],
                    "passed_first": False,
                    "passed": False,
                    "status": "infrastructure_error",
                    "error": str(error),
                    "error_type": type(error).__name__,
                }
                write_json(cfg.output / name / task_id / "result.json", result)
            else:
                result = future.result()
            typer.echo(f"{result['harness']}/{result['task']}: {'PASS' if result['passed'] else 'FAIL'}")
    typer.echo(json.dumps(summarize(cfg.output), indent=2))


@app.command("report")
def report_command(output: Path = typer.Argument(...)):
    typer.echo(json.dumps(summarize(output.resolve()), indent=2))


if __name__ == "__main__":
    app()
