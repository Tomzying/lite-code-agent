"""Load saved trajectories as resumable agent sessions."""

import copy
import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any
from uuid import uuid4


class SessionError(ValueError):
    """A trajectory cannot be resumed safely."""


@dataclass(frozen=True)
class Session:
    path: Path
    data: dict[str, Any]
    modified: float = 0.0

    @property
    def messages(self) -> list[dict]:
        return self.data["messages"]

    @property
    def title(self) -> str:
        return (
            self.data.get("session", {}).get("title")
            or " ".join(
                (
                    self.data.get("memory", {}).get("goal")
                    or next(
                        (
                            m.get("content", "")
                            for m in self.messages
                            if m.get("role") == "user" and isinstance(m.get("content"), str)
                        ),
                        "Untitled",
                    )
                ).split()
            )[:60]
        )

    @property
    def is_completed(self) -> bool:
        last = self.messages[-1]
        extra = last.get("extra", {})
        completed = extra.get("task_status") == "completed" or (
            "task_status" not in extra and extra.get("exit_status") == "Submitted"
        )
        return last.get("role") == "exit" and completed

    def runtime_config(self) -> dict:
        saved = copy.deepcopy(self.data.get("info", {}).get("config", {}))
        agent = saved.get("agent", {})
        model = saved.get("model", {})
        environment = saved.get("environment", {})
        if saved.get("agent_type"):
            agent["agent_class"] = saved["agent_type"]
        if saved.get("model_type"):
            model["model_class"] = saved["model_type"]
        if saved.get("environment_type"):
            environment["environment_class"] = saved["environment_type"]
        tools = self.data.get("tool_configs")
        if tools is None:
            tools = [{"type": name} for name in saved.get("tools", [])]
        tools = [tool for tool in tools if tool.get("type") not in {"submit", "litecode_agent.tools.submit.SubmitTool"}]
        return {"agent": agent, "model": model, "environment": environment, "tools": tools}


def load_session(path: Path | str) -> Session:
    path = Path(path).expanduser().resolve()
    try:
        modified = path.stat().st_mtime
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as e:
        raise SessionError(f"Cannot read trajectory {path}: {e}") from e
    if not isinstance(data, dict) or data.get("trajectory_format") != "lite-code-agent-1":
        raise SessionError("Unsupported trajectory format; expected 'lite-code-agent-1'.")
    if not isinstance(data.get("messages"), list) or not data["messages"]:
        raise SessionError("Trajectory has no conversation messages.")
    if not all(isinstance(message, dict) for message in data["messages"]):
        raise SessionError("Trajectory messages must be objects.")
    for key in ("session", "info", "memory", "output_store", "context_stats"):
        if not isinstance(data.get(key, {}), dict):
            raise SessionError(f"Invalid {key} in {path}")
    config = data.get("info", {}).get("config", {})
    if not isinstance(config, dict) or any(
        not isinstance(config.get(k, {}), dict) for k in ("model", "agent", "environment")
    ):
        raise SessionError(f"Invalid configuration in {path}")
    if any(not isinstance(m.get("extra", {}), dict) for m in data["messages"]):
        raise SessionError(f"Invalid message metadata in {path}")
    if not isinstance(data.get("session", {}).get("title", ""), str) or not isinstance(
        data.get("memory", {}).get("goal", ""), str
    ):
        raise SessionError(f"Invalid title or goal in {path}")
    outputs = path.with_suffix(".outputs")
    if outputs.is_dir() and "output_store" in data:
        data["output_store"]["root"] = str(outputs)
    return Session(path, data, modified)


__all__ = ["Session", "SessionError", "load_session"]


def new_session_path(directory: Path) -> Path:
    return directory / "sessions" / f"{datetime.now():%Y-%m-%d_%H%M%S}_{uuid4().hex[:8]}.traj.json"


def list_sessions(directory: Path, current: Path | None = None) -> list[Session]:
    root = directory / "sessions"
    paths = {
        p for p in root.rglob("*.json") if not any(part.endswith(".outputs") for part in p.relative_to(root).parts)
    }
    legacy = directory / "last_litecode_run.traj.json"
    if legacy.is_file():
        paths.add(legacy)
    if current:
        paths.update(current.parent.glob("*.traj.json"))
    sessions = []
    seen = set()
    for path in paths:
        if current and path.resolve() == current.resolve():
            continue
        try:
            session = load_session(path)
        except SessionError:
            continue
        identity = path.resolve()
        if identity not in seen:
            sessions.append(session)
            seen.add(identity)
    return sorted(sessions, key=lambda session: session.modified, reverse=True)


def write_trajectory(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        temporary.write_text(json.dumps(data, indent=2), encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
