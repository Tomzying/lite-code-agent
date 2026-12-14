"""Conservative failure tracking; no automatic execution or semantic progress claims."""

import hashlib
import json
import re
from copy import deepcopy

PATTERNS = {
    "permission_denied": r"(?im)^.*(?:permission denied|operation not permitted|access is denied).*$",
    "missing_dependency": r"(?im)^.*ModuleNotFoundError:\s*No module named[^\n]*",
    "missing_command": r"(?im)^.*(?:command not found|: [^\n:]+: not found).*$",
}
BLOCKING_CATEGORIES = {"permission_denied", "missing_dependency", "missing_command"}


class ExecutionFailures:
    def __init__(self):
        self.records: dict[str, dict] = {}
        self.sequence = 0

    @staticmethod
    def operation(name: str, arguments: dict) -> str:
        values = dict(arguments)
        if isinstance(values.get("command"), str):
            values["command"] = values["command"].strip()
        return hashlib.sha256(json.dumps([name, values], sort_keys=True, ensure_ascii=False).encode()).hexdigest()

    @staticmethod
    def recovery_candidate(name: str, arguments: dict) -> bool:
        if name in {"apply_patch", "apply_unified_diff", "edit_file", "write_file"}:
            return True
        if name != "bash":
            return False
        command = arguments.get("command", "")
        if re.search(r"[;&|><`\n]|\$\(", command):
            return True
        parts = command.split()
        readonly = {"ls", "pwd", "cat", "rg", "grep", "find", "head", "tail", "wc", "echo", "printf", "which", "stat"}
        if not parts:
            return False
        if parts[0] == "find" and any(part in parts for part in ("-exec", "-execdir", "-delete")):
            return True
        if parts[0] in readonly:
            return False
        return not (parts[0] == "git" and len(parts) > 1 and parts[1] in {"status", "diff", "show", "log"})

    @staticmethod
    def classify(name: str, result) -> tuple[str, str]:
        raw = result.raw_output if result.raw_output is not None else result.output
        text = (result.error + "\n" + raw).strip()
        if result.metadata.get("timed_out") or result.metadata.get("exception_type") == "TimeoutExpired":
            return "timeout", "Command exceeded its execution timeout"
        if (name == "run_test" and result.metadata.get("failed", 0) > 0) or re.search(r"(?m)^FAILED \S+::", raw):
            return "test_failure", next(
                (line[:300] for line in raw.splitlines() if line.startswith("FAILED ")), "Test assertions failed"
            )
        for category, pattern in PATTERNS.items():
            if match := re.search(pattern, text):
                return category, match.group().strip()[:300]
        if name in {"apply_patch", "apply_unified_diff"}:
            return "patch_failure", text[:300]
        return "unknown", text[:300] or f"Exit code {result.returncode}"

    def observe(self, name: str, arguments: dict, result, summary: str) -> dict | None:
        if (
            name in ("read_output", "update_memory")
            or result.metadata.get("protocol_error")
            or result.metadata.get("cancelled")
        ):
            return None
        operation = self.operation(name, arguments)
        self.sequence += 1
        if result.success:
            for record in self.records.values():
                if record["operation"] == operation:
                    record.update(status="resolved", streak=0, last_seen=self.sequence)
                elif self.recovery_candidate(name, arguments) and record["status"] in (
                    "unresolved",
                    "needs_verification",
                ):
                    record.update(status="needs_verification", streak=0, last_seen=self.sequence)
                    record["attempts"] = [*record["attempts"], summary[:300]][-5:]
            return None
        category, evidence = self.classify(name, result)
        # Fingerprint the diagnostic, not progress bars, timing or arbitrary log noise.
        diagnostic = evidence
        if category not in BLOCKING_CATEGORIES:
            raw = result.raw_output if result.raw_output is not None else result.output
            diagnostic += hashlib.sha256((result.error + raw).encode()).hexdigest()
        fingerprint = hashlib.sha256((operation + category + diagnostic).encode()).hexdigest()
        if fingerprint not in self.records:
            self.records[fingerprint] = {
                "id": fingerprint,
                "operation": operation,
                "tool": name,
                "target": summary[:300],
                "category": category,
                "evidence": evidence,
                "count": 0,
                "streak": 0,
                "status": "unresolved",
                "attempts": [],
                "first_seen": self.sequence,
            }
        record = self.records[fingerprint]
        for other in self.records.values():
            if other["operation"] == operation and other["id"] != fingerprint and other["status"] != "resolved":
                other.update(status="superseded", streak=0)
        record.update(
            count=record["count"] + 1, streak=record["streak"] + 1, status="unresolved", last_seen=self.sequence
        )
        return deepcopy(record)

    def snapshot(self) -> dict:
        return {"records": deepcopy(self.records), "sequence": self.sequence}

    def restore(self, state: dict) -> None:
        self.records = deepcopy(state.get("records", {}))
        self.sequence = int(state.get("sequence", 0))


def denoise_failures(messages: list[dict], records: dict) -> list[dict]:
    """Keep tool protocol pairs; replace older diagnostic bodies only in a copied view."""
    context = deepcopy(messages)
    latest = {}
    for index, message in enumerate(context):
        if event := message.get("extra", {}).get("failure_event"):
            latest[event["id"]] = index
    for index, message in enumerate(context):
        event = message.get("extra", {}).get("failure_event")
        if not event:
            continue
        current = records.get(event["id"], event)
        stale = current.get("status") != "unresolved"
        if index != latest[event["id"]] or stale:
            key = "output" if message.get("type") == "function_call_output" else "content"
            message[key] = (
                f"Historical tool failure: {event['category']}; current status={current['status']}; "
                f"occurrences={current['count']}; evidence={current['evidence']}. "
                "This is a historical result, not a new failure."
            )
            if output_id := message.get("extra", {}).get("output_id"):
                message[key] += f" Saved log: {output_id}."
    return context
