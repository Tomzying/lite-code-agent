import shlex

from pydantic import Field

from litecode_agent.tools.types import ToolArguments, ToolContext, ToolResult
from litecode_agent.tools.utils import WorkspacePath, execute_command, truncate_output


class GitDiffArguments(ToolArguments):
    path: WorkspacePath = "."
    staged: bool = False
    max_chars: int = Field(default=10000, ge=1000, le=50000)


class GitDiffTool:
    name = "git_diff"
    description = "Show Git status and a bounded staged or unstaged diff without changing repository state"
    arguments_model = GitDiffArguments

    def __init__(self, **kwargs):
        if kwargs:
            raise ValueError(f"Unknown git_diff configuration: {', '.join(kwargs)}")

    def run(self, arguments: GitDiffArguments, context: ToolContext) -> ToolResult:
        path = shlex.quote(arguments.path)
        cached = " --cached" if arguments.staged else ""
        status_marker = "__LITECODE_STATUS_END__"
        command = (
            'git rev-parse --is-inside-work-tree >/dev/null 2>&1 || { echo "Not a Git repository"; exit 2; }\n'
            f"git status --short -- {path}\nprintf '\n{status_marker}\n'\n"
            f"git diff --no-ext-diff --no-textconv --no-color{cached} -- {path}"
        )
        result = execute_command(context, command, max_chars=None)
        status = result.output.split(f"\n{status_marker}\n", 1)[0] if result.success else ""
        lines = [line for line in status.splitlines() if line]
        result.metadata |= {
            "path": arguments.path,
            "staged": arguments.staged,
            "changed_files": len(lines),
            "untracked_files": len([line for line in lines if line.startswith("??")]),
        }
        if result.success:
            result.output = result.output.replace(f"\n{status_marker}\n", "\n\n--- diff ---\n", 1)
            result.output = "--- status ---\n" + result.output
            result.output, truncation = truncate_output(result.output, arguments.max_chars)
            result.metadata |= truncation
        return result


__all__ = ["GitDiffArguments", "GitDiffTool"]
