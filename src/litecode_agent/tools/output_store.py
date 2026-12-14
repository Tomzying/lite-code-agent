"""Host-side logs independent of the command execution environment."""

import os
import re
import shutil
from pathlib import Path
from tempfile import mkdtemp
from uuid import uuid4

from litecode_agent.tools.types import ToolError


class OutputStore:
    def __init__(self, root: Path | str | None = None):
        self.root = Path(root).resolve() if root else Path(mkdtemp(prefix="litecode-outputs-"))

    def save(self, output: str) -> str:
        self.root.mkdir(parents=True, exist_ok=True)
        output_id = uuid4().hex
        (self.root / f"{output_id}.log").write_text(output, encoding="utf-8")
        return output_id

    def available(self, output_id: str) -> bool:
        if not isinstance(output_id, str) or not re.fullmatch(r"[0-9a-f]{32}", output_id):
            return False
        path = self.root / f"{output_id}.log"
        return not path.is_symlink() and path.is_file() and os.access(path, os.R_OK)

    def path(self, output_id: str) -> Path:
        if not re.fullmatch(r"[0-9a-f]{32}", output_id):
            raise ToolError("Invalid output_id; use the ID returned by a tool")
        path = self.root / f"{output_id}.log"
        if path.is_symlink() or not path.is_file():
            raise ToolError("Output log is missing or unavailable")
        return path

    def export(self, root: Path) -> None:
        root = root.resolve()
        if root == self.root:
            return
        root.mkdir(parents=True, exist_ok=True)
        if self.root.is_dir():
            for path in self.root.glob("*.log"):
                if not path.is_symlink():
                    shutil.copyfile(path, root / path.name)
        self.root = root
