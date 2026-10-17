from pydantic import Field

from litecode_agent.tools.types import ToolArguments, ToolContext, ToolError, ToolResult


class ReadOutputArguments(ToolArguments):
    output_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    start_line: int = Field(default=1, ge=1)
    max_lines: int = Field(default=200, ge=1, le=400)
    offset: int = Field(default=0, ge=0, description="Character offset within start_line; for long lines")


class ReadOutputTool:
    name = "read_output"
    description = (
        "Read a saved tool log by output_id without accessing the workspace. "
        "Returns at most 400 lines and 8000 characters. Use next_line/next_offset to continue."
    )
    arguments_model = ReadOutputArguments

    def run(self, arguments: ReadOutputArguments, context: ToolContext) -> ToolResult:
        if context.output_store is None:
            raise ToolError("No output store is available")
        chunks = []
        remaining = 7500
        next_line, next_offset = arguments.start_line, arguments.offset
        found = False
        with context.output_store.path(arguments.output_id).open(encoding="utf-8", newline="") as log:
            for number, line in enumerate(log, 1):
                if number < arguments.start_line:
                    continue
                found = True
                offset = arguments.offset if number == arguments.start_line else 0
                if offset >= len(line):
                    raise ToolError("offset is beyond the requested line")
                piece = line[offset : offset + remaining]
                chunks.append(piece)
                remaining -= len(piece)
                if offset + len(piece) < len(line):
                    next_line, next_offset = number, offset + len(piece)
                    break
                next_line, next_offset = number + 1, 0
                if remaining == 0 or number == arguments.start_line + arguments.max_lines - 1:
                    break
            else:
                next_line, next_offset = 0, 0
            if next_offset == 0 and next_line and not log.read(1):
                next_line = 0
        if not found:
            raise ToolError("start_line is beyond the output log")
        return ToolResult(
            output=f"Log {arguments.output_id}, from line {arguments.start_line}:\n" + "".join(chunks),
            success=True,
            metadata={
                "output_id": arguments.output_id,
                "next_line": next_line,
                "next_offset": next_offset,
                "output_processed": True,
            },
        )
