"""The `bash` tool: the only tool of phase 2, and the one every environment already supports."""

from pydantic import BaseModel, ConfigDict, Field

from litecode_agent.tools.types import ToolArguments, ToolContext, ToolResult


class BashArguments(ToolArguments):
    command: str = Field(min_length=1, description="The bash command to execute")


class BashToolConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    description: str = "Execute a bash command"
    timeout: int | None = Field(default=None, gt=0)
    """Overrides the environment's own timeout when set."""


class BashTool:
    """Runs a command through the injected environment.

    Deliberately has no subprocess handling of its own: local/docker/bubblewrap/... differences,
    the timeout and the `Submitted` control flow all stay in the environment.
    """

    name = "bash"
    arguments_model = BashArguments

    def __init__(self, *, config_class: type = BashToolConfig, **kwargs):
        self.config = config_class(**kwargs)

    @property
    def description(self) -> str:
        return self.config.description

    def run(self, arguments: BashArguments, context: ToolContext) -> ToolResult:
        # Only pass what is set: environments have their own defaults for cwd and timeout.
        kwargs: dict = {"cwd": str(context.workspace)} if context.workspace else {}
        if self.config.timeout is not None:
            kwargs["timeout"] = self.config.timeout
        output = context.environment.execute({"command": arguments.command}, **kwargs)
        returncode = output.get("returncode", -1)
        return ToolResult(
            output=output.get("output", ""),
            success=returncode == 0,
            returncode=returncode,
            error=output.get("exception_info") or "",
            metadata=output.get("extra", {}),
            raw_output=output.get("output", ""),
        )
