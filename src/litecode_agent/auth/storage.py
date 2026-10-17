"""Private, atomic credential files. Never include their contents in trajectories."""

import json
import os
from pathlib import Path
from uuid import uuid4

from filelock import FileLock

from litecode_agent import global_config_dir


class CredentialStore:
    def __init__(self, directory: Path | None = None):
        self.directory = directory if directory is not None else global_config_dir / "auth"

    def path(self, profile: str) -> Path:
        if not profile or len(profile) > 64 or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in profile):
            raise ValueError("Account profile must contain only letters, digits, '-' and '_'")
        return self.directory / f"{profile}.json"

    def prepare(self) -> None:
        self.directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.directory.chmod(0o700)

    def lock(self, profile: str) -> FileLock:
        self.prepare()
        return FileLock(str(self.path(profile)) + ".lock", timeout=40, mode=0o600)

    def load(self, profile: str) -> dict:
        path = self.path(profile)
        return json.loads(path.read_text()) if path.is_file() else {}

    def save(self, profile: str, data: dict) -> None:
        self.prepare()
        path = self.path(profile)
        temporary = self.directory / f".{uuid4().hex}.tmp"
        descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        os.close(descriptor)
        try:
            temporary.write_text(json.dumps(data), encoding="utf-8")
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)

    def host_id(self) -> str:
        installation = CredentialStore(self.directory / "installation")
        with installation.lock("host"):
            data = installation.load("host")
            if not data:
                data = {"id": f"urn:uuid:{uuid4()}"}
                installation.save("host", data)
            return data["id"]

    def profiles(self) -> list[str]:
        return sorted(path.stem for path in self.directory.glob("*.json"))

    def clear_tokens(self, profile: str) -> None:
        data = self.load(profile)
        if data:
            self.save(profile, {key: data[key] for key in ("client_id", "subject", "email") if key in data})
