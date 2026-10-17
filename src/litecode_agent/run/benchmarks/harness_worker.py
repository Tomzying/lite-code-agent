"""Trusted subprocess entry point. No API call is made by the benchmark controller."""

import json
import sys
import time
from pathlib import Path


def run_litecode(payload: dict) -> dict:
    started = time.monotonic()
    from litecode_agent.agents.default import DefaultAgent
    from litecode_agent.config import get_config_from_spec
    from litecode_agent.environments.sandbox import SandboxEnvironment
    from litecode_agent.exceptions import UserInterruption
    from litecode_agent.models import get_model
    from litecode_agent.protocols import ModelRuntimeControl
    from litecode_agent.run.benchmarks.exercism_data import write_json
    from litecode_agent.run.benchmarks.explicit_edit import grade_exact
    from litecode_agent.tools import get_tools
    from litecode_agent.utils.serialize import recursive_merge

    class BenchmarkAgent(DefaultAgent):
        def call_tool(self, call):
            result = super().call_tool(call)
            evaluation = payload.get("exact_grade")
            first = Path(payload["metrics_file"]).with_name("first-edit.json")
            if evaluation and call.name == evaluation["tool"] and not first.exists():
                write_json(
                    first, grade_exact(Path(payload["workspace"]), evaluation) | {"tool_success": result.success}
                )
            return result

        def call_tools(self, calls):
            results = super().call_tools(calls)
            evaluation = payload.get("exact_grade")
            first_turn = Path(payload["metrics_file"]).with_name("first-edit-turn.json")
            if evaluation and any(call.name == evaluation["tool"] for call in calls) and not first_turn.exists():
                write_json(first_turn, grade_exact(Path(payload["workspace"]), evaluation))
            return results

        def save(self, path, *extra_dicts) -> dict:
            trajectory = super().save(path, *extra_dicts)
            write_json(Path(payload["metrics_file"]), litecode_usage(trajectory))
            return trajectory

    config = recursive_merge(get_config_from_spec("litecode.yaml"), payload.get("config", {}))
    config["agent"].pop("agent_class", None)
    for key in ("mode", "confirm_exit", "render_markdown", "render_tool_output", "display_mode", "whitelist_actions"):
        config["agent"].pop(key, None)
    config["agent"] |= {
        "output_path": payload["trajectory"],
        "step_limit": payload["max_calls"],
        "cost_limit": payload["cost_limit"],
    }
    config["model"] |= payload["model"]
    agent = BenchmarkAgent(
        get_model(config=config["model"]),
        SandboxEnvironment(cwd=payload["workspace"]),
        tools=get_tools(config.get("tools")),
        **(
            config["agent"]
            | {
                "wall_time_limit_seconds": max(
                    1, int(payload["timeout"] - (time.monotonic() - started) - min(5, payload["timeout"] / 10))
                )
            }
        ),
    )
    if stop_file := payload.get("exact_grade", {}).get("stop_file"):

        def check_stop() -> None:
            if Path(stop_file).exists():
                raise UserInterruption(
                    {
                        "role": "exit",
                        "content": "Benchmark stopped after request failures",
                        "extra": {"exit_status": "BenchmarkStopped", "submission": ""},
                    }
                )

        if isinstance(agent.model, ModelRuntimeControl):
            agent.model.set_interrupt_check(check_stop)
    try:
        agent.run(payload["prompt"])
    finally:
        agent.save(Path(payload["trajectory"]))
    return litecode_usage(agent.serialize())


def litecode_usage(trajectory: dict) -> dict:
    stats = trajectory.get("info", {}).get("model_stats", {})
    usage = {
        "input_tokens": 0,
        "output_tokens": 0,
        "reasoning_tokens": 0,
        "cache_read_tokens": 0,
        "cache_write_tokens": None,
        "model_calls": stats.get("api_calls", 0),
        "cost_usd": stats.get("instance_cost", 0) if stats.get("cost_complete", True) else None,
        "reported_cost_usd": stats.get("instance_cost", 0),
        "cost_complete": stats.get("cost_complete", True),
        "source": "litecode-provider-usage",
    }
    requests = [
        message if message.get("object") == "response" else message.get("extra", {}).get("response", {})
        for message in trajectory.get("messages", [])
    ]
    requests += [{"usage": event.get("usage", {})} for event in trajectory.get("summary_requests", [])]
    reported = [
        response.get("usage", {}) for response in requests if isinstance(response, dict) and response.get("usage")
    ]
    events = trajectory.get("model_requests", [])
    unified = bool(events) and all(event.get("schema_version") == 1 for event in events)
    if unified:
        reported = [
            event["usage"]
            for event in events
            if (event.get("usage") or {}).get("input_tokens") is not None
            and (event.get("usage") or {}).get("output_tokens") is not None
        ]
        usage["source"] = "litecode-request-records"
    usage["usage_requests"] = len(reported)
    complete = len(reported) == (len(events) if unified else stats.get("api_calls", 0))
    if unified:
        complete = complete and len({event["query"] for event in events}) == stats.get("api_calls", 0)
        usage["cost_complete"] = usage["cost_complete"] and all(event.get("cost_usd") is not None for event in events)
        if not usage["cost_complete"]:
            usage["cost_usd"] = None
    usage["usage_complete"] = complete
    usage["reported_input_tokens"] = sum(value.get("prompt_tokens", value.get("input_tokens", 0)) for value in reported)
    usage["reported_output_tokens"] = sum(
        value.get("completion_tokens", value.get("output_tokens", 0)) for value in reported
    )
    usage["input_tokens"] = (
        sum(value.get("prompt_tokens", value.get("input_tokens", 0)) for value in reported) if complete else None
    )
    usage["output_tokens"] = (
        sum(value.get("completion_tokens", value.get("output_tokens", 0)) for value in reported) if complete else None
    )
    reasoning = [
        value.get("reasoning_tokens")
        if unified
        else (value.get("completion_tokens_details") or value.get("output_tokens_details") or {}).get(
            "reasoning_tokens"
        )
        for value in reported
    ]
    cached = [
        value.get("cache_read_tokens")
        if unified
        else value.get(
            "prompt_cache_hit_tokens",
            (value.get("prompt_tokens_details") or value.get("input_tokens_details") or {}).get("cached_tokens"),
        )
        for value in reported
    ]
    usage["reported_reasoning_tokens"] = sum(reasoning) if all(value is not None for value in reasoning) else None
    usage["reasoning_tokens"] = sum(reasoning) if complete and all(value is not None for value in reasoning) else None
    usage["cache_read_tokens"] = sum(cached) if complete and all(value is not None for value in cached) else None
    usage["exit_status"] = trajectory.get("info", {}).get("exit_status", "")
    usage["format_errors"] = sum(
        message.get("extra", {}).get("interrupt_type") == "FormatError" for message in trajectory.get("messages", [])
    )
    usage["summary_calls"] = len(trajectory.get("summary_requests", []))
    return usage


def run_mini(payload: dict) -> dict:
    if payload.get("source_path"):
        sys.path.insert(0, payload["source_path"])
    import os

    os.environ["MSWEA_SILENT_STARTUP"] = "1"
    os.environ["MSWEA_GLOBAL_CONFIG_DIR"] = str(Path(payload["workspace"]) / ".mini-config")
    from minisweagent.agents.default import DefaultAgent
    from minisweagent.config import get_config_from_spec
    from minisweagent.environments.local import LocalEnvironment
    from minisweagent.models import get_model
    from minisweagent.utils.serialize import recursive_merge

    from litecode_agent.environments.sandbox import SandboxEnvironment

    class MiniSandbox(SandboxEnvironment):
        def _check_finished(self, output: dict):
            LocalEnvironment._check_finished(self, output)

    config = recursive_merge(get_config_from_spec("default.yaml"), payload.get("config", {}))
    config["agent"].pop("agent_class", None)
    config["agent"] |= {
        "output_path": payload["trajectory"],
        "step_limit": payload["max_calls"],
        "wall_time_limit_seconds": payload["timeout"],
        "cost_limit": payload["cost_limit"],
    }
    config["model"] |= payload["model"]
    config["model"].setdefault("model_class", "litellm_textbased")
    agent = DefaultAgent(get_model(config=config["model"]), MiniSandbox(cwd=payload["workspace"]), **config["agent"])
    try:
        info = agent.run(payload["prompt"])
    finally:
        agent.save(Path(payload["trajectory"]))
    requests = [m.get("extra", {}).get("response", {}).get("usage", {}) for m in agent.messages]
    reported = [u for u in requests if u]
    complete = len(reported) == agent.n_calls
    return {
        "input_tokens": sum(u.get("prompt_tokens", 0) for u in reported) if complete else None,
        "output_tokens": sum(u.get("completion_tokens", 0) for u in reported) if complete else None,
        "reasoning_tokens": None,
        "cache_read_tokens": None,
        "cache_write_tokens": None,
        "model_calls": agent.n_calls,
        "cost_usd": agent.cost,
        "exit_status": info.get("exit_status"),
        "source": "mini-provider-usage",
    }


def run_aider(payload: dict) -> dict:
    from aider.coders import Coder
    from aider.io import InputOutput
    from aider.models import Model

    model = Model(payload["model_name"])
    model.extra_params = (model.extra_params or {}) | payload.get("config", {}).get("model_kwargs", {})
    coder = Coder.create(
        main_model=model,
        edit_format=payload.get("edit_format", "whole"),
        io=InputOutput(yes=True, pretty=False, fancy_input=False),
        fnames=payload["solutions"],
        use_git=False,
        stream=False,
        auto_commits=False,
        auto_lint=False,
        auto_test=False,
    )
    coder.run(with_message=payload["prompt"])
    return {
        "input_tokens": coder.total_tokens_sent,
        "output_tokens": coder.total_tokens_received,
        "reasoning_tokens": None,
        "cache_read_tokens": None,
        "cache_write_tokens": None,
        "model_calls": None,
        "cost_usd": coder.total_cost,
        "source": "aider-native-counters",
    }


if __name__ == "__main__":
    payload = json.loads(Path(sys.argv[1]).read_text())
    result = {"litecode": run_litecode, "mini": run_mini, "aider": run_aider}[payload["kind"]](payload)
    Path(payload["metrics_file"]).write_text(json.dumps(result, indent=2) + "\n")
