import os
import platform
import signal
import subprocess
import time
from collections.abc import Callable
from typing import Any

from pydantic import BaseModel

from litecode_agent.exceptions import Submitted
from litecode_agent.utils.serialize import public_config, recursive_merge


class LocalEnvironmentConfig(BaseModel):
    cwd: str = ""
    env: dict[str, str] = {}
    timeout: int = 30


class LocalEnvironment:
    def __init__(self, *, config_class: type = LocalEnvironmentConfig, **kwargs):
        """This class executes bash commands directly on the local machine."""
        self.config = config_class(**kwargs)
        self.cancel_requested: Callable[[], bool] | None = None

    def execute(self, action: dict, cwd: str = "", *, timeout: int | None = None) -> dict[str, Any]:
        """Execute a command in the local environment and return the result as a dict."""
        command = action.get("command", "")
        cwd = cwd or self.config.cwd or os.getcwd()
        try:
            output = _run(
                command, cwd, os.environ | self.config.env, timeout or self.config.timeout, self.cancel_requested
            )
        except Exception as e:
            raw_output = getattr(e, "output", None)
            raw_output = (
                raw_output.decode("utf-8", errors="replace") if isinstance(raw_output, bytes) else (raw_output or "")
            )
            output = {
                "output": raw_output,
                "returncode": -1,
                "exception_info": f"An error occurred while executing the command: {e}",
                "extra": {"exception_type": type(e).__name__, "exception": str(e)},
            }
        self._check_finished(output)
        return output

    def _check_finished(self, output: dict):
        """Raises Submitted if the output indicates task completion."""
        lines = output.get("output", "").lstrip().splitlines(keepends=True)
        if lines and lines[0].strip() == "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT" and output["returncode"] == 0:
            submission = "".join(lines[1:])
            raise Submitted(
                {
                    "role": "exit",
                    "content": submission,
                    "extra": {"exit_status": "Submitted", "submission": submission},
                }
            )

    def get_template_vars(self, **kwargs) -> dict[str, Any]:
        return recursive_merge(self.config.model_dump(), platform.uname()._asdict(), os.environ, kwargs)

    def serialize(self) -> dict:
        return {
            "info": {
                "config": {
                    "environment": public_config(self.config.model_dump(mode="json")),
                    "environment_type": f"{self.__class__.__module__}.{self.__class__.__name__}",
                }
            }
        }


def _run(command: str, cwd: str, env: dict[str, str], timeout: int, cancel: Callable[[], bool] | None = None) -> dict:
    """Keep draining stdout while checking cancellation and the original deadline."""

    def cancelled(output: str) -> dict:
        return {"output": output, "returncode": -1, "exception_info": "Cancelled by user", "extra": {"cancelled": True}}

    if cancel and cancel():
        return cancelled("")
    process = subprocess.Popen(
        command,
        shell=True,
        text=True,
        cwd=cwd,
        env=env,
        encoding="utf-8",
        errors="replace",
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        start_new_session=os.name == "posix",
    )
    deadline = time.monotonic() + timeout
    while True:
        remaining = max(0, deadline - time.monotonic())
        try:
            stdout, _ = process.communicate(timeout=min(0.1, remaining) if cancel else remaining)
            return {"output": stdout, "returncode": process.returncode, "exception_info": ""}
        except subprocess.TimeoutExpired:
            stopping = cancel and cancel()
            if not stopping and time.monotonic() < deadline:
                continue
            os.killpg(process.pid, signal.SIGKILL) if os.name == "posix" else process.kill()
            stdout, _ = process.communicate()
            if stopping:
                return cancelled(stdout)
            raise subprocess.TimeoutExpired(command, timeout, output=stdout)
