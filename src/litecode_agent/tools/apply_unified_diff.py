import base64
import re
import shlex

from pydantic import BaseModel, ConfigDict, Field, field_validator

from litecode_agent.tools.types import ToolArguments, ToolContext, ToolResult
from litecode_agent.tools.utils import MutationText, execute_command, validate_workspace_path


def patch_paths(patch: str) -> list[str]:
    if re.search(r"^\*\*\* (?:Begin|Update File|Add File|Delete File|End) Patch", patch, re.MULTILINE):
        raise ValueError("use a unified diff with --- a/path and +++ b/path, not *** Begin Patch markers")
    paths = []
    for match in re.finditer(r"^(?:---|\+\+\+)\s+([^\t\n]+)", patch, re.MULTILINE):
        path = match.group(1)
        if path == "/dev/null":
            continue
        if path.startswith(('"', "'")):
            raise ValueError("quoted patch paths are not supported")
        path = path[2:] if path.startswith(("a/", "b/")) else path
        validate_workspace_path(path)
        if path not in paths:
            paths.append(path)
    return paths


class ApplyUnifiedDiffArguments(ToolArguments):
    patch: MutationText = Field(
        min_length=1,
        description="Standard unified diff with unchanged context lines. Example:\n--- a/file.py\n+++ b/file.py\n@@ -1,2 +1,2 @@\n-old\n+new\n unchanged\n\nUse workspace-relative paths; do not use *** Begin Patch. Hunk counts are recalculated automatically.",
    )

    @field_validator("patch")
    @classmethod
    def validate_patch(cls, patch: str) -> str:
        if not patch_paths(patch):
            raise ValueError("patch needs --- a/path and +++ b/path headers for a workspace file")
        return patch


class ApplyUnifiedDiffToolConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    timeout: int = Field(default=30, ge=1, le=300)


class ApplyUnifiedDiffTool:
    name = "apply_unified_diff"
    description = "Apply a checked standard unified diff to workspace files; not the *** Begin Patch format"
    arguments_model = ApplyUnifiedDiffArguments

    def __init__(self, *, config_class: type = ApplyUnifiedDiffToolConfig, **kwargs):
        self.config = config_class(**kwargs)

    def run(self, arguments: ApplyUnifiedDiffArguments, context: ToolContext) -> ToolResult:
        paths = patch_paths(arguments.patch)
        encoded = base64.b64encode(arguments.patch.encode()).decode()
        command = (
            "tmp=$(mktemp) || exit 2\ntrap 'rm -f \"$tmp\"' EXIT\n"
            'if base64 --help 2>&1 | grep -q -- "--decode"; then decode="base64 --decode"; else decode="base64 -D"; fi\n'
            f'printf %s {shlex.quote(encoded)} | $decode >"$tmp" || exit 2\n'
            'if git apply --check "$tmp" 2>/dev/null; then git apply "$tmp";\n'
            'else git apply --recount --check "$tmp" && git apply --recount "$tmp"; fi'
        )
        result = execute_command(context, command, timeout=self.config.timeout)
        result.metadata |= {"target_files": paths, "patch_chars": len(arguments.patch)}
        if result.success:
            result.metadata["changed_files"] = paths
            result.output = f"Applied patch to {len(paths)} file(s):\n" + "\n".join(paths)
        elif "corrupt patch" in result.output:
            result.output = (
                result.output.rstrip("\n")
                + "\nCheck unified-diff syntax: file headers, @@ hunk counts, and space/+/- line prefixes."
            )
        elif "patch does not apply" in result.output or "patch failed" in result.output:
            result.output += "\nRead the current target region and regenerate the diff with unchanged context lines. No zero-context hunks."
        return result


__all__ = ["ApplyUnifiedDiffArguments", "ApplyUnifiedDiffTool", "patch_paths"]
