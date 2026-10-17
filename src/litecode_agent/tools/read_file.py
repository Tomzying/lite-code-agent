import json
import shlex

from pydantic import BaseModel, ConfigDict, Field, model_validator

from litecode_agent.tools.types import ToolArguments, ToolContext, ToolResult
from litecode_agent.tools.utils import WorkspacePath, checked_path_command, execute_command, truncate_output


class ReadFileArguments(ToolArguments):
    path: WorkspacePath
    start_line: int = Field(default=1, ge=1)
    end_line: int = Field(default=200, ge=1)

    @model_validator(mode="after")
    def validate_range(self):
        if self.end_line < self.start_line:
            raise ValueError("end_line must be greater than or equal to start_line")
        if self.end_line - self.start_line + 1 > 400:
            raise ValueError("at most 400 lines can be read at once")
        return self


class ReadFileToolConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    max_chars: int = Field(default=12000, ge=1000, le=50000)


class ReadFileTool:
    name = "read_file"
    description = "Read a bounded line range from a UTF-8 workspace file with line numbers and newline metadata. Requires python3."
    arguments_model = ReadFileArguments

    def __init__(self, *, config_class: type = ReadFileToolConfig, **kwargs):
        self.config = config_class(**kwargs)

    def run(self, arguments: ReadFileArguments, context: ToolContext) -> ToolResult:
        script = (
            "import json,re,sys;from pathlib import Path;"
            "raw=Path(sys.argv[1]).read_bytes();"
            "sys.exit('Binary file is not supported') if b'\\x00' in raw else None;"
            "lines=[m[1] for m in re.finditer(r'([^\\r\\n]*)(\\r\\n|\\r|\\n|$)',raw.decode('utf-8')) if m[0]];"
            f"[print(f'{{i:6d}} | {{line}}') for i,line in enumerate(lines,1) if {arguments.start_line}<=i<={arguments.end_line}];"
            "crlf=raw.count(b'\\r\\n');counts={'CRLF':crlf,'LF':raw.count(b'\\n')-crlf,'CR':raw.count(b'\\r')-crlf};"
            "kinds=[k for k,v in counts.items() if v];"
            "print('__LITECODE_FILE_INFO__='+json.dumps({'line_endings':'mixed' if len(kinds)>1 else kinds[0] if kinds else 'none',"
            "'line_ending_counts':counts,'ends_with_newline':raw.endswith((b'\\n',b'\\r')),'byte_count':len(raw)}))"
        )
        body = (
            f'[ -f "$target" ] || {{ echo "Not a regular file"; exit 2; }}\npython3 -c {shlex.quote(script)} "$target"'
        )
        result = execute_command(
            context,
            checked_path_command(arguments.path, body),
            max_chars=None,
        )
        result.metadata |= {
            "path": arguments.path,
            "start_line": arguments.start_line,
            "end_line": arguments.end_line,
        }
        if result.success:
            content, marker, details = result.output.rpartition("__LITECODE_FILE_INFO__=")
            if marker:
                result.metadata |= json.loads(details)
                result.output = content
            result.output = f"{arguments.path}:{arguments.start_line}-{arguments.end_line}\n\n{result.output}"
            result.raw_output = result.output
            result.output, truncation = truncate_output(result.output, self.config.max_chars)
            result.metadata |= truncation
        return result


__all__ = ["ReadFileArguments", "ReadFileTool"]
