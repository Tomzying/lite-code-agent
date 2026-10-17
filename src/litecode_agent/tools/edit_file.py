import json
import shlex
from pathlib import Path

from pydantic import Field

from litecode_agent.tools.types import ToolArguments, ToolContext, ToolResult
from litecode_agent.tools.utils import WorkspacePath, execute_command, truncate_output


def mutate_file(arguments: ToolArguments, context: ToolContext) -> ToolResult:
    result = execute_command(
        context,
        shlex.join(
            ["python3", "-c", Path(__file__).with_name("file_mutation.py").read_text(), arguments.model_dump_json()]
        ),
        max_chars=None,
    )
    if result.success:
        details = json.loads(result.output)
        diff, truncation = truncate_output(details.pop("diff"), 10000)
        result.metadata |= details | truncation
        result.output = ("Updated " if details["changed"] else "No changes to ") + str(arguments.path) + "\n" + diff
    return result


class TextEdit(ToolArguments):
    old_text: str = Field(min_length=1, description="Unique text in the original file, without read_file line numbers")
    new_text: str


class EditFileArguments(ToolArguments):
    path: WorkspacePath
    edits: list[TextEdit] = Field(min_length=1)


class EditFileTool:
    name = "edit_file"
    description = (
        "Make targeted replacements in an existing UTF-8 file. Each old_text must uniquely match the original file; "
        "exact matches write new_text literally; line-ending-insensitive matches adapt LF-only new_text to the "
        "matched or file line ending. Edits must not overlap. All edits are validated before writing. Requires python3 in the target "
        "environment."
    )
    arguments_model = EditFileArguments

    def run(self, arguments: EditFileArguments, context: ToolContext) -> ToolResult:
        return mutate_file(arguments, context)
