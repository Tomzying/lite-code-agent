from pydantic import Field

from litecode_agent.memory import MemoryItem
from litecode_agent.tools.types import ToolArguments, ToolContext, ToolResult


class UpdateMemoryArguments(ToolArguments):
    goal: str | None = Field(default=None, max_length=4000)
    plan: list[MemoryItem] | None = Field(default=None, max_length=50)
    add_completed: list[MemoryItem] = Field(default_factory=list, max_length=50)
    add_findings: list[MemoryItem] = Field(default_factory=list, max_length=50)
    add_changes: list[MemoryItem] = Field(default_factory=list, max_length=50)
    add_tests: list[MemoryItem] = Field(default_factory=list, max_length=50)
    add_failures: list[MemoryItem] = Field(default_factory=list, max_length=50)
    next_step: str | None = Field(default=None, max_length=2000)


class UpdateMemoryTool:
    name = "update_memory"
    description = "Update durable working memory with important progress, findings, failures, and next steps"
    arguments_model = UpdateMemoryArguments

    def run(self, arguments: UpdateMemoryArguments, context: ToolContext) -> ToolResult:
        if context.memory is None:
            return ToolResult(output="Working memory is unavailable", success=False, returncode=1)
        context.memory.update(arguments.model_dump())
        return ToolResult(output="Working memory updated", success=True, metadata={"memory_updated": True})


__all__ = ["UpdateMemoryArguments", "UpdateMemoryTool"]
