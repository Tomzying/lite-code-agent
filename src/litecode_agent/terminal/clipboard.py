"""Read text or a PNG image from the macOS clipboard."""

import base64
import json
import subprocess
import sys
from pathlib import Path
from uuid import uuid4

from litecode_agent import global_config_dir
from litecode_agent.models.utils.openai_multimodal import register_clipboard_image

SCRIPT = """
ObjC.import('AppKit');
var board = $.NSPasteboard.generalPasteboard;
var image = board.dataForType('public.png');
if (image.isNil()) {
    var tiff = board.dataForType('public.tiff');
    if (!tiff.isNil()) image = $.NSBitmapImageRep.imageRepWithData(tiff).representationUsingTypeProperties(4, $({}));
}
JSON.stringify(!image.isNil() ? {image: ObjC.unwrap(image.base64EncodedStringWithOptions(0))} :
    {text: ObjC.unwrap(board.stringForType('public.utf8-plain-text')) || ''});
"""


def read_clipboard(directory: Path | None = None) -> str:
    if sys.platform != "darwin":
        raise ValueError("Image paste currently requires macOS. Use your terminal's text paste shortcut.")
    result = subprocess.run(["/usr/bin/osascript", "-l", "JavaScript", "-e", SCRIPT], capture_output=True, text=True, timeout=5)
    if result.returncode:
        raise ValueError("Could not read the system clipboard. Copy the image again and retry.")
    return clipboard_content(json.loads(result.stdout), directory or global_config_dir / "attachments")


def clipboard_content(payload: dict, directory: Path) -> str:
    if not payload.get("image"):
        return payload.get("text") or ""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"clipboard-{uuid4().hex}.png"
    data = base64.b64decode(payload["image"], validate=True)
    path.write_bytes(data)
    return register_clipboard_image(path, data)
