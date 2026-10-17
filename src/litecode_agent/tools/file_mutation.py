"""Text mutations executed inside the selected environment (standard library only)."""

import difflib
import fcntl
import json
import os
import re
import stat
import sys
import tempfile
from pathlib import Path


def mutate(arguments: dict) -> dict:
    root = Path.cwd().resolve()
    target = root / arguments["path"]
    if target.is_symlink():
        raise SystemExit("Refusing to replace a symbolic link")
    target = target.resolve()
    if not target.is_relative_to(root):
        raise SystemExit("Path escapes the workspace")
    if target.exists() and not target.is_file():
        raise SystemExit("Target is not a regular file")
    exists = target.exists()
    if "edits" in arguments and not exists:
        raise SystemExit("File does not exist; use write_file to create it")
    if "content" in arguments and exists and not arguments["overwrite"]:
        raise SystemExit("File exists; set overwrite=true for an intentional complete rewrite")
    original = target.read_bytes() if exists else b""
    if b"\x00" in original:
        raise SystemExit("Binary files are not supported")
    old = original.decode("utf-8")
    if "edits" in arguments:
        bom = "\ufeff" if old.startswith("\ufeff") else ""
        body = old.removeprefix("\ufeff")
        offsets = [0, *(match.end() for match in re.finditer(r"\r\n|\r|[^\r]", body))]
        base = body.replace("\r\n", "\n").replace("\r", "\n")
        replacements = []
        for index, edit in enumerate(arguments["edits"]):
            needle = edit["old_text"]
            start = body.find(needle)
            source = body
            fallback = start < 0
            if fallback:
                needle = needle.replace("\r\n", "\n").replace("\r", "\n")
                source = base
                start = source.find(needle)
            if start < 0:
                raise SystemExit(f"edits[{index}].old_text was not found. No changes written.")
            if source.find(needle, start + 1) >= 0:
                raise SystemExit(
                    f"edits[{index}].old_text matches multiple regions; include more context. No changes written."
                )
            end = start + len(needle)
            replacement = edit["new_text"]
            if fallback:
                start, end = offsets[start], offsets[end]
                if "\r" not in replacement:
                    ending_match = re.search(r"\r\n|\r|\n", body[start:end]) or re.search(r"\r\n|\r|\n", body)
                    replacement = replacement.replace("\n", ending_match.group() if ending_match else "\n")
            replacements.append((start, end, replacement))
        replacements.sort()
        if any(left[1] > right[0] for left, right in zip(replacements, replacements[1:])):
            raise SystemExit("Edits overlap; merge them into one replacement. No changes written.")
        new = body
        for start, end, replacement in reversed(replacements):
            new = new[:start] + replacement + new[end:]
        new = bom + new
    else:
        new = arguments["content"]
    changed = new != old or not exists
    if changed:
        target.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary = tempfile.mkstemp(dir=target.parent, prefix=".litecode-")
        try:
            with os.fdopen(descriptor, "wb") as stream:
                stream.write(new.encode("utf-8"))
                if exists:
                    os.fchmod(stream.fileno(), stat.S_IMODE(target.stat().st_mode))
            os.replace(temporary, target)
        finally:
            Path(temporary).unlink(missing_ok=True)
    return {
        "changed_files": [arguments["path"]] if changed else [],
        "diff": "".join(
            line if line.endswith("\n") else line + "\n\\ No newline at end of file\n"
            for line in difflib.unified_diff(
                old.splitlines(keepends=True),
                new.splitlines(keepends=True),
                fromfile=arguments["path"],
                tofile=arguments["path"],
            )
        ),
        "changed": changed,
    }


if __name__ == "__main__":
    # Lock the workspace directory so tool processes serialize read/modify/write operations.
    lock = os.open(Path.cwd(), os.O_RDONLY)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX)
        print(json.dumps(mutate(json.loads(sys.argv[1])), ensure_ascii=False))
    finally:
        os.close(lock)
