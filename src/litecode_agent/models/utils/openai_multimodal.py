"""Utilities for handling multimodal content in OpenAI-style messages."""

import base64
import copy
import hashlib
import re
from pathlib import Path
from typing import Any

_attachments: dict[str, bytes] = {}


def register_clipboard_image(path: Path, data: bytes) -> str:
    marker = f"[Attached image: {path.resolve()}]"
    _attachments[marker] = hashlib.sha256(data).digest()
    return marker


def _attachment(match: re.Match) -> str:
    marker = match[0]
    missing = "[Image unavailable. Paste the image again.]"
    if marker not in _attachments:
        return missing
    path = Path(match[1])
    if path.is_symlink() or not path.is_file():
        return missing
    try:
        data = path.read_bytes()
    except OSError:
        return missing
    if hashlib.sha256(data).digest() != _attachments[marker]:
        return missing
    return (
        "<LITECODE_MULTIMODAL_CONTENT><CONTENT_TYPE>image_url</CONTENT_TYPE>data:image/png;base64,"
        + base64.b64encode(data).decode()
        + "</LITECODE_MULTIMODAL_CONTENT>"
    )


DEFAULT_MULTIMODAL_REGEX = (
    r"(?s)<LITECODE_MULTIMODAL_CONTENT><CONTENT_TYPE>(.+?)</CONTENT_TYPE>(.+?)</LITECODE_MULTIMODAL_CONTENT>"
)


def _expand_content_string(*, content: str, pattern: str) -> list[dict]:
    """Expand a content string, replacing multimodal tags with structured content."""
    matches = list(re.finditer(pattern, content))
    if not matches:
        return [{"type": "text", "text": content}]
    result = []
    last_end = 0
    for match in matches:
        text_before = content[last_end : match.start()]
        if text_before:
            result.append({"type": "text", "text": text_before})
        content_type = match.group(1).strip()
        extracted = match.group(2).strip()
        if content_type == "image_url":
            result.append({"type": "image_url", "image_url": {"url": extracted}})
        last_end = match.end()
    text_after = content[last_end:]
    if text_after:
        result.append({"type": "text", "text": text_after})
    return result


def expand_multimodal_content(content: Any, *, pattern: str) -> Any:
    """Recursively expand multimodal content in messages.
    Note: Returns copy of content, original content is not modified.
    """
    if (
        isinstance(content, dict)
        and content.get("role") == "user"
        and not content.get("extra", {}).get("memory_context")
        and isinstance(content.get("content"), str)
        and "[Attached image: /" in content["content"]
    ):
        content = dict(content)
        content["content"] = re.sub(r"\[Attached image: (/[^\n]+?)\]", _attachment, content["content"])
        pattern = DEFAULT_MULTIMODAL_REGEX
    if not pattern:
        return content
    content = copy.deepcopy(content)
    if isinstance(content, str):
        return _expand_content_string(content=content, pattern=pattern)
    if isinstance(content, list):
        return [expand_multimodal_content(item, pattern=pattern) for item in content]
    if isinstance(content, dict):
        if "content" not in content:
            return content
        content["content"] = expand_multimodal_content(content["content"], pattern=pattern)
        return content
    return str(content)
