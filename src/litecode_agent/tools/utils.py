import shlex
import time
from pathlib import PurePosixPath
from typing import Annotated

from pydantic import AfterValidator

from litecode_agent.tools.types import ToolContext, ToolResult


def validate_workspace_path(path: str) -> str:
    if not path or "\x00" in path or PurePosixPath(path).is_absolute() or ".." in PurePosixPath(path).parts:
        raise ValueError("path must be a non-empty workspace-relative path without '..'")
    return path


WorkspacePath = Annotated[str, AfterValidator(validate_workspace_path)]


def validate_mutation_text(text: str) -> str:
    for offset, character in enumerate(text):
        if ord(character) < 32 and character not in "\t\n\r":
            if character == "\x00":
                raise ValueError(f"must not contain NUL characters (U+0000 at offset {offset})")
            raise ValueError(
                f"must not contain control character U+{ord(character):04X} at offset {offset}; "
                "this may be a corrupted Unicode escape"
            )
    return text


MutationText = Annotated[str, AfterValidator(validate_mutation_text)]


def checked_path_command(path: str, body: str) -> str:
    return (
        f"root=$(pwd -P)\ntarget=$(realpath -- {shlex.quote(path)}) || exit 2\n"
        'case "$target" in "$root"|"$root"/*) ;; *) echo "Path escapes the workspace"; exit 2;; esac\n'
        f"{body}"
    )


def truncate_output(output: str, max_chars: int) -> tuple[str, dict]:
    if len(output) <= max_chars:
        return output, {"truncated": False, "original_chars": len(output), "returned_chars": len(output)}
    marker = f"\n... {len(output) - max_chars} characters omitted ...\n"
    head = (max_chars - len(marker)) // 2
    truncated = output[:head] + marker + output[-(max_chars - len(marker) - head) :]
    return truncated, {"truncated": True, "original_chars": len(output), "returned_chars": len(truncated)}


def execute_command(
    context: ToolContext,
    command: str,
    *,
    timeout: int | None = None,
    max_chars: int | None = 10000,
    success_codes: tuple[int, ...] = (0,),
) -> ToolResult:
    started = time.monotonic()
    output = context.environment.execute(
        {"command": command},
        cwd=str(context.workspace) if context.workspace else "",
        timeout=timeout,
    )
    raw = output.get("output", "")
    text, truncation = truncate_output(raw, max_chars) if max_chars is not None else (raw, {})
    metadata = {**output.get("extra", {}), **truncation, "duration": time.monotonic() - started}
    metadata["timed_out"] = metadata.get("exception_type") == "TimeoutExpired"
    returncode = output.get("returncode", -1)
    error = output.get("exception_info") or ""
    return ToolResult(
        output=text,
        success=returncode in success_codes and not error,
        returncode=returncode,
        error=error,
        metadata=metadata,
        raw_output=raw,
    )


__all__ = ["MutationText", "WorkspacePath", "checked_path_command", "execute_command", "truncate_output"]
