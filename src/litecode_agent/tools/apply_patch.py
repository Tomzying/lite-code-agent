import json
import re
import shlex
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, field_validator

from litecode_agent.tools.codex_patch import RESULT_MARKER
from litecode_agent.tools.types import ToolArguments, ToolContext, ToolResult
from litecode_agent.tools.utils import execute_command


class ApplyPatchArguments(ToolArguments):
    patch: str = Field(
        min_length=1,
        description=(
            "Codex patch text, beginning with *** Begin Patch and ending with *** End Patch. "
            "Use *** Add File: path with + lines, *** Delete File: path, or *** Update File: path. "
            "Updates use @@ or @@ context anchors, space-prefixed unchanged lines, - removals and + additions. "
            "Optional *** Move to: path follows an Update header; *** End of File anchors a chunk to EOF. "
            "Paths must be workspace-relative. Do not use unified-diff ---/+++ headers or numeric @@ ranges.\n"
            "*** Begin Patch\n*** Update File: app.py\n@@ def main():\n-    old()\n+    new()\n*** End Patch"
        ),
    )

    @field_validator("patch")
    @classmethod
    def reject_nul(cls, patch: str) -> str:
        if "\x00" in patch:
            raise ValueError("patch must not contain NUL characters")
        return patch


class ApplyPatchToolConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    timeout: int = Field(default=30, ge=1, le=300)
    preserve_line_endings: bool = True


class ApplyPatchTool:
    name = "apply_patch"
    description = (
        "Apply Codex-format patches to add, delete, update or move files without Git. "
        "Context matching tries exact, whitespace and Unicode punctuation normalization, selecting the first "
        "match in source order. Include sufficient context. Operations run sequentially; failure may leave "
        "earlier changes applied. Read the error and changed_files before retrying. "
        "Existing-file updates preserve line endings and the final-newline state by default. Requires python3."
    )
    arguments_model = ApplyPatchArguments

    def __init__(self, *, config_class: type = ApplyPatchToolConfig, **kwargs):
        self.config = config_class(**kwargs)

    def run(self, arguments: ApplyPatchArguments, context: ToolContext) -> ToolResult:
        result = execute_command(
            context,
            shlex.join(
                ["python3", "-c", Path(__file__).with_name("codex_patch.py").read_text(), arguments.patch]
                + (["--preserve-line-endings"] if self.config.preserve_line_endings else [])
            ),
            timeout=self.config.timeout,
            max_chars=None,
        )
        marker = re.search(rf"^{RESULT_MARKER}([^\n]+)\n?", result.output, re.MULTILINE)
        if marker:
            details = json.loads(marker[1])
            parsed = details.pop("parsed")
            result.metadata |= details
            result.output = (result.output[: marker.start()] + result.output[marker.end() :]).strip()
            if not parsed:
                result.metadata["protocol_error"] = True
                result.error = result.output
        else:
            result.metadata["delta_exact"] = False
        if diagnostic := patch_diagnostic(arguments.patch):
            if not result.success:
                result.output += "\n" + diagnostic
            elif "only context" in diagnostic:
                result.output += "\nWarning: " + diagnostic
        result.raw_output = result.output
        result.metadata["patch_chars"] = len(arguments.patch)
        return result


def patch_diagnostic(patch: str) -> str:
    lines = patch.splitlines()
    # A numeric-looking anchor can be literal source text; leave anchor matching to the core.
    numeric = any(re.fullmatch(r"@@ -\d+(?:,\d+)? \+\d+(?:,\d+)? @@.*|@@ -\d+(?:,\d+)? @@", line) for line in lines)
    if numeric:
        return (
            "This resembles a unified-diff numeric hunk header rather than a Codex context anchor. "
            "Replace the numeric header with @@ or @@ followed by an actual source anchor. "
            "Use space-prefixed context, -old and +new lines. Example:\n"
            "*** Begin Patch\n*** Update File: file.py\n@@\n-old\n+new\n*** End Patch"
        )
    if any(line.startswith("*** Update File: ") for line in lines) and not any(
        line.startswith(("+", "-", "*** Move to: ", "*** Delete File: ", "*** Add File: ")) for line in lines
    ):
        return "Update contains only context and expresses no text change. Use -old and +new lines, or answer normally if no edit is needed."
    return ""


__all__ = ["ApplyPatchArguments", "ApplyPatchTool"]
