"""Python port of OpenAI Codex apply-patch, revision 7a08c5f6271e818d832eb9061dac935936e2b539.

Derived from Apache-2.0 licensed OpenAI code; see third_party/codex/NOTICE.
Paths are restricted to the litecode workspace. Operations retain upstream ordering.
"""

import fcntl
import json
import os
import re
import sys
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path


class PatchError(SystemExit):
    """A rejected patch, displayed without a Python traceback."""


@dataclass
class Chunk:
    context: str | None = None
    old: list[str] = field(default_factory=list)
    new: list[str] = field(default_factory=list)
    context_indices: list[tuple[int, int]] = field(default_factory=list)
    eof: bool = False


@dataclass
class Hunk:
    kind: str
    path: str
    contents: str = ""
    move_path: str | None = None
    chunks: list[Chunk] = field(default_factory=list)


class StreamingPatchParser:
    def __init__(self) -> None:
        self.buffer = ""
        self.mode = "start"
        self.line = 0
        self.hunk_line = 0
        self.hunks: list[Hunk] = []
        self.environment_id: str | None = None

    def invalid(self, message: str) -> None:
        raise PatchError(f"Invalid patch hunk on line {self.line}: {message}")

    def ensure_update(self, line: str) -> None:
        if not self.hunks or self.hunks[-1].kind != "update":
            return
        hunk = self.hunks[-1]
        if not hunk.chunks:
            raise PatchError(
                f"Invalid patch hunk on line {self.hunk_line}: Update file hunk for path '{hunk.path}' is empty"
            )
        if not hunk.chunks[-1].old and not hunk.chunks[-1].new:
            self.invalid(
                "Update hunk does not contain any lines"
                if line == "*** End Patch"
                else f"Unexpected line found in update hunk: '{line}'"
            )

    def header(self, line: str) -> bool:
        if self.mode == "patch" and line.startswith("*** Environment ID:"):
            if self.environment_id is not None:
                raise PatchError("Invalid patch: apply_patch environment_id cannot be specified more than once")
            self.environment_id = line[len("*** Environment ID:") :].strip()
            if not self.environment_id:
                raise PatchError("Invalid patch: apply_patch environment_id cannot be empty")
            return True
        if line == "*** End Patch":
            self.ensure_update(line)
            self.mode = "end"
            return True
        for marker, kind in (
            ("*** Add File: ", "add"),
            ("*** Delete File: ", "delete"),
            ("*** Update File: ", "update"),
        ):
            if line.startswith(marker):
                self.ensure_update(line)
                self.hunks.append(Hunk(kind, line[len(marker) :]))
                self.mode = kind
                self.hunk_line = self.line
                return True
        return False

    def process(self, line: str) -> None:
        trimmed = line.strip()
        if self.mode == "start":
            if trimmed != "*** Begin Patch":
                raise PatchError("Invalid patch: The first line of the patch must be '*** Begin Patch'")
            self.mode = "patch"
            return
        if self.mode == "end":
            if trimmed:
                raise PatchError("Invalid patch: The last line of the patch must be '*** End Patch'")
            return
        update_line = line.rstrip()
        if self.header(update_line if self.mode == "update" else trimmed):
            return
        if self.mode == "add" and line.startswith("+"):
            self.hunks[-1].contents += line[1:] + "\n"
            return
        if self.mode != "update":
            self.invalid(
                f"'{trimmed}' is not a valid hunk header. Valid hunk headers: '*** Add File: {{path}}', '*** Delete File: {{path}}', '*** Update File: {{path}}'"
            )
        hunk = self.hunks[-1]
        marker = update_line == "@@" or update_line.startswith("@@ ")
        if hunk.chunks and hunk.chunks[-1].eof:
            if not update_line:
                return
            if not marker:
                self.invalid(f"Expected update hunk to start with a @@ context marker, got: '{line}'")
        if not hunk.chunks and hunk.move_path is None and update_line.startswith("*** Move to: "):
            hunk.move_path = update_line[len("*** Move to: ") :]
            return
        if marker:
            if hunk.chunks and not hunk.chunks[-1].old and not hunk.chunks[-1].new:
                self.invalid(f"Unexpected line found in update hunk: '{line}'")
            hunk.chunks.append(Chunk(context=update_line[3:] if update_line.startswith("@@ ") else None))
            return
        if update_line == "*** End of File":
            if hunk.chunks:
                if not hunk.chunks[-1].old and not hunk.chunks[-1].new:
                    self.invalid("Update hunk does not contain any lines")
                hunk.chunks[-1].eof = True
            return
        if not line or line[0] in " +-":
            if not hunk.chunks:
                hunk.chunks.append(Chunk())
            chunk = hunk.chunks[-1]
            if not line or line.startswith(" "):
                chunk.context_indices.append((len(chunk.old), len(chunk.new)))
                chunk.old.append(line[1:] if line else "")
                chunk.new.append(line[1:] if line else "")
            elif line.startswith("+"):
                chunk.new.append(line[1:])
            else:
                chunk.old.append(line[1:])
            return
        self.invalid(f"Unexpected line found in update hunk: '{line}'. Every line should start with ' ', '+', or '-'")

    def push_delta(self, delta: str) -> list[Hunk]:
        self.buffer += delta
        while "\n" in self.buffer:
            line, self.buffer = self.buffer.split("\n", 1)
            self.line += 1
            self.process(line.removesuffix("\r"))
        return deepcopy(self.hunks)

    def finish(self) -> list[Hunk]:
        if self.buffer:
            self.line += 1
            line, self.buffer = self.buffer, ""
            if line.strip() == "*** End Patch":
                self.ensure_update(line.strip())
                self.mode = "end"
            else:
                self.process(line)
        if self.mode != "end":
            raise PatchError("Invalid patch: The last line of the patch must be '*** End Patch'")
        return deepcopy(self.hunks)


def parse_patch(patch: str) -> list[Hunk]:
    lines = [line.removesuffix("\r") for line in patch.strip().split("\n")] if patch.strip() else []
    if len(lines) >= 4 and lines[0].rstrip("\r") in {"<<EOF", "<<'EOF'", '<<"EOF"'} and lines[-1].endswith("EOF"):
        lines = lines[1:-1]
    if not lines:
        raise PatchError("Invalid patch: The last line of the patch must be '*** End Patch'")
    if lines[0].strip() != "*** Begin Patch":
        raise PatchError("Invalid patch: The first line of the patch must be '*** Begin Patch'")
    if lines[-1].strip() != "*** End Patch":
        raise PatchError("Invalid patch: The last line of the patch must be '*** End Patch'")
    parser = StreamingPatchParser()
    parser.push_delta("\n".join(lines))
    return parser.finish()


PUNCTUATION = str.maketrans(
    {
        **dict.fromkeys("‐‑‒–—―−", "-"),
        **dict.fromkeys("‘’‚‛", "'"),
        **dict.fromkeys("“”„‟", '"'),
        **dict.fromkeys("\u00a0\u2002\u2003\u2004\u2005\u2006\u2007\u2008\u2009\u200a\u202f\u205f\u3000", " "),
    }
)


def seek_sequence(lines: list[str], pattern: list[str], start: int = 0, eof: bool = False) -> int | None:
    if not pattern:
        return start
    if len(pattern) > len(lines):
        return None
    beginning = max(start, len(lines) - len(pattern)) if eof else start
    for normalize in (lambda s: s, str.rstrip, str.strip, lambda s: s.strip().translate(PUNCTUATION)):
        expected = [normalize(line) for line in pattern]
        for index in range(beginning, len(lines) - len(pattern) + 1):
            if [normalize(line) for line in lines[index : index + len(pattern)]] == expected:
                return index
    return None


def compute_replacements(lines: list[str], chunks: list[Chunk], path: str) -> list[tuple[int, int, list[str]]]:
    replacements = []
    cursor = 0
    for chunk in chunks:
        if chunk.context is not None:
            index = seek_sequence(lines, [chunk.context], cursor)
            if index is None:
                raise PatchError(f"Failed to find context '{chunk.context}' in {path}")
            cursor = index + 1
        if not chunk.old:
            replacements.append((len(lines), 0, chunk.new))
            continue
        pattern, new = chunk.old, chunk.new
        found = seek_sequence(lines, pattern, cursor, chunk.eof)
        if found is None and pattern[-1] == "":
            pattern = pattern[:-1]
            new = new[:-1] if new and new[-1] == "" else new
            found = seek_sequence(lines, pattern, cursor, chunk.eof)
        if found is None:
            raise PatchError(f"Failed to find expected lines in {path}:\n" + "\n".join(chunk.old))
        old_start = new_start = 0
        for old_context, new_context in chunk.context_indices:
            if old_context >= len(pattern) or new_context >= len(new):
                break
            if old_start != old_context or new_start != new_context:
                replacements.append((found + old_start, old_context - old_start, new[new_start:new_context]))
            old_start, new_start = old_context + 1, new_context + 1
        if old_start != len(pattern) or new_start != len(new):
            replacements.append((found + old_start, len(pattern) - old_start, new[new_start:]))
        cursor = found + len(pattern)
    return sorted(replacements, key=lambda replacement: replacement[0])


def derive_contents(
    contents: str, chunks: list[Chunk], path: str = "file", *, preserve_line_endings: bool = False
) -> str:
    source = [(match[1], match[2]) for match in re.finditer(r"([^\r\n]*)(\r\n|\r|\n|$)", contents) if match[0]]
    ending = next((ending for _, ending in source if ending), "\n")
    replacements = compute_replacements([text for text, _ in source], chunks, path)
    updated = []
    cursor = 0
    for start, count, new in replacements:
        updated.extend(source[cursor:start])
        replaced = source[start : start + count]
        local_ending = next((terminator for _, terminator in replaced if terminator), "")
        if not local_ending:
            local_ending = (source[start - 1][1] if start else "") or ending
        updated.extend(
            (
                text,
                replaced[index][1]
                if preserve_line_endings and index < len(replaced)
                else local_ending
                if preserve_line_endings
                else ending,
            )
            for index, text in enumerate(new)
        )
        cursor = start + count
    updated.extend(source[cursor:])
    if preserve_line_endings:
        updated = [
            (text, terminator or ending) if index < len(updated) - 1 else (text, terminator)
            for index, (text, terminator) in enumerate(updated)
        ]
        if source and updated:
            updated[-1] = (updated[-1][0], (updated[-1][1] or ending) if source[-1][1] else "")
        return "".join(text + terminator for text, terminator in updated)
    return "".join(text + (terminator or ending) for text, terminator in updated)


def checked_path(name: str) -> Path:
    root = Path.cwd().resolve()
    path = Path(name)
    if path.is_absolute() or not name or ".." in path.parts or path == Path("."):
        raise PatchError(f"Patch path must be workspace-relative: {name}")
    if not (root / path).resolve().is_relative_to(root):
        raise PatchError(f"Patch path escapes workspace: {name}")
    for parent in (path, *path.parents):
        if parent.is_symlink():
            raise PatchError(f"Symlink patch paths are not supported: {name}")
    return path


def apply_hunks(hunks: list[Hunk], report: dict, *, preserve_line_endings: bool = False) -> str:
    if not hunks:
        raise PatchError("No files were modified.")
    affected: dict[str, list[str]] = {"A": [], "M": [], "D": []}
    for hunk in hunks:
        path = checked_path(hunk.path)
        if hunk.kind == "delete":
            if not path.is_file():
                raise PatchError(f"Failed to delete file {hunk.path}: not a file or does not exist")
            path.unlink()
            report["changed_files"].append(hunk.path)
            affected["D"].append(hunk.path)
            continue
        destination = checked_path(hunk.move_path) if hunk.move_path is not None else path
        if hunk.kind == "update" and not path.is_file():
            raise PatchError(f"Failed to read file to update {hunk.path}: not a file or does not exist")
        contents = (
            derive_contents(
                path.read_bytes().decode("utf-8"), hunk.chunks, hunk.path, preserve_line_endings=preserve_line_endings
            )
            if hunk.kind == "update"
            else hunk.contents
        )
        if destination.is_dir():
            raise PatchError(f"Failed to write file {destination}: is a directory")
        destination.parent.mkdir(parents=True, exist_ok=True)
        # A failed direct write may have truncated a file, so delta accuracy becomes unknown.
        report["delta_exact"] = False
        destination.write_bytes(contents.encode("utf-8"))
        report["delta_exact"] = True
        report["changed_files"].append(str(destination))
        if hunk.move_path is not None:
            path.unlink()
            report["changed_files"].append(hunk.path)
        affected["A" if hunk.kind == "add" else "M"].append(hunk.move_path or hunk.path)
    return "Success. Updated the following files:\n" + "\n".join(
        f"{kind} {path}" for kind, paths in affected.items() for path in paths
    )


RESULT_MARKER = "__LITECODE_PATCH_RESULT__="


def main() -> None:
    report = {"changed_files": [], "delta_exact": True, "parsed": False}
    lock = os.open(Path.cwd(), os.O_RDONLY)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX)
        hunks = parse_patch(sys.argv[1])
        report["parsed"] = True
        report["target_files"] = list(
            dict.fromkeys(path for hunk in hunks for path in (hunk.path, hunk.move_path) if path)
        )
        preserve = "--preserve-line-endings" in sys.argv[2:]
        report["preserve_line_endings"] = preserve
        print(apply_hunks(hunks, report, preserve_line_endings=preserve))
    finally:
        os.close(lock)
        print(RESULT_MARKER + json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
