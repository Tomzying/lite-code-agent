"""macOS local command isolation. Unsupported or unavailable sandboxes fail closed."""

import json
import os
import platform
import shlex
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from pydantic import Field

from litecode_agent.environments.local import LocalEnvironment, LocalEnvironmentConfig, _run


class SandboxUnavailable(RuntimeError):
    pass


class SandboxEnvironmentConfig(LocalEnvironmentConfig):
    read_paths: list[str] = Field(default_factory=list, description="Explicit additional readable paths")
    write_paths: list[str] = Field(default_factory=list, description="Explicit additional writable paths")
    network_access: bool = False
    read_only: bool = False


class SandboxEnvironment(LocalEnvironment):
    def __init__(self, *, config_class=SandboxEnvironmentConfig, **kwargs):
        if platform.system() != "Darwin" or not Path("/usr/bin/sandbox-exec").is_file():
            raise SandboxUnavailable(
                "Local sandbox requires macOS Seatbelt. Use a configured container or explicitly select --unsafe-local; no unsandboxed fallback was performed."
            )
        super().__init__(config_class=config_class, **kwargs)
        self.workspace = Path(self.config.cwd or Path.cwd()).resolve()
        if not self.workspace.is_dir() or self.workspace == Path("/") or self.workspace == Path.home():
            raise ValueError("Choose a project directory, not the filesystem root or home directory")
        self.config.cwd = str(self.workspace)
        self._work = TemporaryDirectory(prefix="litecode-sandbox-work-")
        self._policy = TemporaryDirectory(prefix="litecode-sandbox-policy-")
        self.temp = Path(self._work.name).resolve()
        self.profile_path = Path(self._policy.name).resolve() / "policy.sb"
        self.read_roots = [
            (self.workspace / p).resolve()
            for p in (
                "/usr",
                "/bin",
                "/sbin",
                "/System",
                "/Library",
                "/Applications",
                "/dev",
                "/private/etc",
                "/private/var/select",
                "/usr/local",
                "/opt/homebrew",
                sys.prefix,
                sys.base_prefix,
                str(Path(sys.executable).resolve().parent.parent),
                str(self.workspace),
                str(self.temp),
                *self.config.read_paths,
                *self.config.write_paths,
            )
        ]
        self.write_roots = [
            self.workspace,
            self.temp,
            *[(self.workspace / p).resolve() for p in self.config.write_paths],
        ]
        if self.config.read_only:
            self.write_roots = [self.temp]
        self.profile_path.write_text(self.profile(), encoding="utf-8")
        probe = self.execute({"command": "printf litecode-sandbox-ready"})
        if probe["returncode"] != 0 or probe.get("exception_info"):
            raise SandboxUnavailable(
                f"Seatbelt startup failed: {probe.get('output') or probe.get('exception_info') or probe['returncode']}. No unsandboxed fallback was performed."
            )

    @staticmethod
    def filters(paths: list[Path]) -> str:
        return " ".join(
            f"(subpath {json.dumps(str(path), ensure_ascii=False)})"
            for path in dict.fromkeys([*paths, *[p.resolve() for p in paths]])
        )

    def profile(self) -> str:
        # Root inode and directory metadata are needed by dyld/realpath; this grants no subtree file contents.
        rules = [
            "(version 1)",
            "(deny default)",
            "(allow process-exec)",
            "(allow process-fork)",
            "(allow process-info* (target same-sandbox))",
            "(allow signal (target same-sandbox))",
            "(allow sysctl-read)",
            '(allow mach-lookup (global-name "com.apple.system.opendirectoryd.libinfo"))',
            '(allow file-read* (literal "/"))',
            "(allow file-read-metadata)",
            f"(allow file-read* {self.filters(self.read_roots)})",
            f"(allow file-map-executable {self.filters(self.read_roots)})",
            f"(allow file-write* {self.filters(self.write_roots)})",
            '(allow file-write-data (literal "/dev/null"))',
            '(allow file-ioctl (literal "/dev/null") (literal "/dev/urandom"))',
        ]
        if self.config.network_access:
            rules.append("(allow network*)")
        protected = [
            self.workspace / ".git",
            self.workspace / ".agents",
            self.workspace / ".codex",
            self.workspace / ".env",
            Path(sys.prefix).resolve(),
            Path(sys.base_prefix).resolve(),
            Path.home() / ".ssh",
            Path.home() / ".aws",
            Path.home() / ".codex",
            Path("/Library/Keychains"),
            Path(self._policy.name).resolve(),
        ]
        git = self.workspace / ".git"
        if git.is_file():
            text = git.read_text().strip()
            if text.startswith("gitdir:"):
                target = (self.workspace / text[7:].strip()).resolve()
                # External worktree metadata requires an explicit read_paths grant.
                protected.append(target)
        rules.append(f"(deny file-write* {self.filters(protected)})")
        secrets = [
            self.workspace / ".env",
            Path.home() / ".ssh",
            Path.home() / ".aws",
            Path.home() / ".codex",
            Path("/Library/Keychains"),
            Path(self._policy.name).resolve(),
        ]
        rules.append(f"(deny file-read* {self.filters(secrets)})")
        return "\n".join(rules)

    def command_env(self) -> dict[str, str]:
        safe = {key: os.environ[key] for key in ("PATH", "LANG", "LC_ALL", "LC_CTYPE", "TERM") if key in os.environ}
        safe |= {
            "HOME": str(self.temp),
            "TMPDIR": str(self.temp),
            "TMP": str(self.temp),
            "TEMP": str(self.temp),
            "PYTHONDONTWRITEBYTECODE": "1",
            "GIT_OPTIONAL_LOCKS": "0",
            "PAGER": "cat",
        }
        safe |= self.config.env
        # User settings may supply tool-specific values, but cannot source startup files or inject code into the host wrapper.
        for key in ("BASH_ENV", "ENV", "DYLD_INSERT_LIBRARIES", "LD_PRELOAD", "PYTHONPATH", "PYTHONHOME"):
            safe.pop(key, None)
        return safe

    def execute(self, action: dict, cwd: str = "", *, timeout: int | None = None) -> dict:
        target = Path(cwd or self.config.cwd).resolve()
        if not any(target == root or root in target.parents for root in [self.workspace, *self.write_roots]):
            return {
                "output": "Working directory is outside sandbox writable roots",
                "returncode": 1,
                "exception_info": "",
                "extra": {"sandbox": "seatbelt", "sandbox_denied": True},
            }
        command = shlex.join(
            [
                "/usr/bin/sandbox-exec",
                "-f",
                str(self.profile_path),
                "/bin/sh",
                "-c",
                action.get("command", ""),
                str(target / ".litecode-command"),
            ]
        )
        try:
            output = _run(command, str(target), self.command_env(), timeout or self.config.timeout, self.cancel_requested)
        except subprocess.TimeoutExpired as error:
            raw = error.output or ""
            output = {
                "output": raw.decode(errors="replace") if isinstance(raw, bytes) else raw,
                "returncode": -1,
                "exception_info": "Sandbox command timed out",
                "extra": {"exception_type": "TimeoutExpired"},
            }
        output.setdefault("extra", {})["sandbox"] = "seatbelt"
        if not self.config.read_only:
            self._check_finished(output)
        return output

    def get_template_vars(self, **kwargs) -> dict:
        return {**self.config.model_dump(), **platform.uname()._asdict(), **self.command_env(), **kwargs}

    def serialize(self) -> dict:
        data = super().serialize()
        data["sandbox_policy"] = {
            "backend": "seatbelt",
            "workspace": str(self.workspace),
            "read_paths": list(map(str, self.read_roots)),
            "write_paths": list(map(str, self.write_roots)),
            "network_access": self.config.network_access,
            "fail_closed": True,
        }
        return data
