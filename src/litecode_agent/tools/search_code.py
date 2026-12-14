import re
import shlex

from pydantic import BaseModel, ConfigDict, Field, field_validator

from litecode_agent.tools.types import ToolArguments, ToolContext, ToolResult
from litecode_agent.tools.utils import WorkspacePath, checked_path_command, execute_command, truncate_output


class SearchCodeArguments(ToolArguments):
    query: str = Field(min_length=1, description="Regular expression to search for")
    path: WorkspacePath = Field(default=".", description="Workspace-relative directory or file")
    file_pattern: str = Field(default="", description="Optional glob such as '*.py'")
    max_results: int = Field(default=20, ge=1, le=100)

    @field_validator("query", "file_pattern")
    @classmethod
    def reject_nul(cls, value: str) -> str:
        if "\x00" in value:
            raise ValueError("NUL characters are not supported")
        return value


class SearchCodeToolConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    max_chars: int = Field(default=10000, ge=1000, le=50000)


class SearchCodeTool:
    name = "search_code"
    description = "Search workspace code with a regular expression and return bounded path:line matches"
    arguments_model = SearchCodeArguments

    def __init__(self, *, config_class: type = SearchCodeToolConfig, **kwargs):
        self.config = config_class(**kwargs)

    def run(self, arguments: SearchCodeArguments, context: ToolContext) -> ToolResult:
        query = shlex.quote(arguments.query)
        path = shlex.quote(arguments.path)
        glob = f" --glob {shlex.quote(arguments.file_pattern)}" if arguments.file_pattern else ""
        grep = (
            f"find {path} -type f -name {shlex.quote(arguments.file_pattern)} -exec grep -n -H -I -E -- {query} {{}} +"
            if arguments.file_pattern
            else f"grep -R -n -H -I -E --exclude-dir=.git -- {query} {path}"
        )
        marker = "__LITECODE_MATCH_COUNT__="
        body = (
            "tmp=$(mktemp) || exit 2\ntrap 'rm -f \"$tmp\"' EXIT\n"
            'cd "$root" || exit 2\n'
            f"if command -v rg >/dev/null 2>&1; then rg --line-number --no-heading --color=never{glob} -- {query} {path}; "
            f'elif command -v grep >/dev/null 2>&1; then {grep}; else echo "search_code requires rg or grep"; exit 127; fi '
            '>"$tmp" 2>&1\nstatus=$?\n'
            'if [ "$status" -gt 1 ]; then cat "$tmp"; exit "$status"; fi\n'
            f'total=$(wc -l <"$tmp" | tr -d " ")\nhead -n {arguments.max_results} "$tmp"\n'
            f'printf "\\n{marker}%s\\n" "$total"'
        )
        result = execute_command(context, checked_path_command(arguments.path, body), max_chars=None)
        if not result.success:
            return result
        match = re.search(rf"\n{marker}(\d+)\s*$", result.output)
        total = int(match.group(1)) if match else 0
        raw = result.output[: match.start()] if match else result.output
        raw = raw.rstrip("\n")
        result.raw_output = raw
        bounded, truncation = truncate_output(raw, self.config.max_chars)
        result.output = bounded
        result.metadata |= truncation | {
            "matches": total,
            "result_limit_reached": total > arguments.max_results,
            "text_truncated": truncation["truncated"],
            "max_results": arguments.max_results,
            "path": arguments.path,
        }
        result.metadata["truncated"] = result.metadata["truncated"] or total > arguments.max_results
        return result


__all__ = ["SearchCodeArguments", "SearchCodeTool"]
