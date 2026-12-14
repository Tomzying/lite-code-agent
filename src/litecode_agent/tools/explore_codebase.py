"""Opt-in, bounded read-only exploration. Never enabled on child agents."""

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from litecode_agent.agents.subagent import explore
from litecode_agent.environments.sandbox import SandboxEnvironment
from litecode_agent.tools.types import ToolArguments, ToolContext, ToolError, ToolResult


class ExploreArguments(ToolArguments):
    tasks: list[Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=12000)]] = Field(
        min_length=1, max_length=3, description="Independent self-contained questions. Children cannot see our chat."
    )


class ExploreConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    max_workers: int = Field(3, ge=1, le=3)
    step_limit: int = Field(5, ge=1, le=12)
    timeout: int = Field(90, ge=1, le=600)


class ExploreCodebaseTool:
    name = "explore_codebase"
    description = (
        "Delegate up to three independent code searches in one batch. Read-only workers return "
        "findings and source references. Use for cross-module investigation, not simple lookups."
    )
    arguments_model = ExploreArguments

    def __init__(self, **kwargs):
        self.config = ExploreConfig(**kwargs)

    def run(self, arguments: ExploreArguments, context: ToolContext) -> ToolResult:
        if context.parent is None or not isinstance(context.environment, SandboxEnvironment):
            raise ToolError("Exploration requires a Seatbelt agent. No local fallback.")
        return explore(context.parent, arguments.tasks, **self.config.model_dump())
