"""Protocols for the core components of lite-code-agent.

By the magic of protocols & duck typing, you can pretty much ignore these,
unless you want static type checking.

These live in their own module (rather than in ``__init__.py``) so that any
component can import them without pulling in package initialization.
``__init__.py`` re-exports them for backwards compatibility.
"""

from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol, runtime_checkable


class Model(Protocol):
    """Protocol for language models."""

    config: Any

    def query(self, messages: list[dict[str, str]], **kwargs) -> dict: ...

    def format_message(self, **kwargs) -> dict: ...

    def format_observation_messages(
        self, message: dict, outputs: list[dict], template_vars: dict | None = None
    ) -> list[dict]: ...

    def get_template_vars(self, **kwargs) -> dict[str, Any]: ...

    def serialize(self) -> dict: ...


class Environment(Protocol):
    """Protocol for execution environments."""

    config: Any

    def execute(self, action: dict, cwd: str = "", *, timeout: int | None = None) -> dict[str, Any]: ...

    def get_template_vars(self, **kwargs) -> dict[str, Any]: ...

    def serialize(self) -> dict: ...


class Agent(Protocol):
    """Protocol for agents."""

    config: Any

    def run(self, task: str, **kwargs) -> dict: ...

    def resume(self, trajectory: dict, task: str = "") -> dict: ...

    def save(self, path: Path | None, *extra_dicts) -> dict: ...


__all__ = ["Agent", "Environment", "Model"]


@runtime_checkable
class ModelRuntimeControl(Protocol):
    def restore_runtime(self, state: dict) -> None: ...

    def set_interrupt_check(self, check: Callable[[], None] | None) -> None: ...


@runtime_checkable
class PortableHistoryModel(Protocol):
    portable_history: bool

    def validate_history(self, messages: list[dict]) -> None: ...
