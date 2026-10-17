"""Pinned Exercism Python snapshot used by the multi-harness benchmark."""

import hashlib
import io
import json
import zipfile
from pathlib import Path

import requests

SOURCE = "https://github.com/exercism/python"
COMMIT = "be41e19ae2a8242c1c03a2a16b802da20f41081b"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def inventory(root: Path) -> dict:
    tasks = []
    for directory in sorted((root / "exercises/practice").iterdir()):
        config = json.loads((directory / ".meta/config.json").read_text())
        solutions, tests = config["files"]["solution"], config["files"]["test"]
        instructions = [".docs/instructions.md"]
        if (directory / ".docs/instructions.append.md").is_file():
            instructions.append(".docs/instructions.append.md")
        files = solutions + tests + instructions
        for name in files:
            path = directory / name
            if not path.is_file() or not path.resolve().is_relative_to(directory.resolve()):
                raise ValueError(f"Invalid exercise file: {name}")
        tasks.append(
            {
                "id": directory.name,
                "solutions": solutions,
                "tests": tests,
                "instructions": instructions,
                "sha256": {name: digest(directory / name) for name in files},
            }
        )
    return {
        "format": "litecode-exercism-1",
        "source": SOURCE,
        "commit": COMMIT,
        "protocol": "custom-agent-loop-hidden-tests",
        "tasks": tasks,
    }


def download(root: Path) -> dict:
    if root.exists() and any(root.iterdir()):
        raise ValueError(f"Destination is not empty: {root}")
    response = requests.get(f"https://codeload.github.com/exercism/python/zip/{COMMIT}", timeout=90)
    response.raise_for_status()
    root.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        for member in archive.infolist():
            parts = Path(member.filename).parts[1:]
            if member.is_dir() or not parts:
                continue
            path = root.joinpath(*parts)
            if not path.resolve().is_relative_to(root.resolve()):
                raise ValueError("Unsafe archive path")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(archive.read(member))
    manifest = inventory(root)
    manifest["archive_sha256"] = hashlib.sha256(response.content).hexdigest()
    write_json(root / "manifest.json", manifest)
    return manifest


def load_dataset(root: Path) -> dict:
    manifest = json.loads((root / "manifest.json").read_text())
    if manifest.get("format") != "litecode-exercism-1":
        raise ValueError("Unsupported dataset manifest")
    for task in manifest["tasks"]:
        directory = root / "exercises/practice" / task["id"]
        for name, expected in task["sha256"].items():
            if digest(directory / name) != expected:
                raise ValueError(f"Dataset modified: {task['id']}/{name}")
    return manifest
