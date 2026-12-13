from pydantic import Field

from litecode_agent.tools.edit_file import mutate_file
from litecode_agent.tools.types import ToolArguments, ToolContext, ToolResult
from litecode_agent.tools.utils import MutationText, WorkspacePath


class WriteFileArguments(ToolArguments):
    path: WorkspacePath
    content: MutationText
    overwrite: bool = Field(
        default=True,
        description="Defaults to true: replace existing files with the complete content. Set false to create only.",
    )


class WriteFileTool:
    name = "write_file"
    description = (
        "Create a UTF-8 file or intentionally rewrite an entire file, including a short implementation stub. "
        "Existing files are overwritten by default; supply complete file content. Read existing files before rewriting. Parent directories are created. "
        "Requires python3 in the target environment."
    )
    arguments_model = WriteFileArguments

    def run(self, arguments: WriteFileArguments, context: ToolContext) -> ToolResult:
        return mutate_file(arguments, context)
