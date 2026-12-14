import base64
import json
import subprocess
import sys

import pytest

from litecode_agent.models.openai_response_model import OpenAIResponseModel
from litecode_agent.models.utils.budget import estimate_payload
from litecode_agent.terminal.clipboard import SCRIPT, clipboard_content

PNG = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4nGP4z8DwHwAFAAH/iZk9HQAAAABJRU5ErkJggg=="


def test_image_attachment_reaches_responses_without_base64_in_editor(tmp_path):
    marker = clipboard_content({"image": PNG}, tmp_path)
    assert marker.startswith("[Attached image: /") and PNG not in marker
    assert next(tmp_path.glob("*.png")).read_bytes() == base64.b64decode(PNG)
    model = OpenAIResponseModel(model_name="gpt-6-sol")
    message = model.format_message(role="user", content="Describe this " + marker)
    wire = model._prepare_messages_for_api([message])
    assert wire[0]["content"] == [
        {"type": "input_text", "text": "Describe this "},
        {"type": "input_image", "image_url": "data:image/png;base64," + PNG, "detail": "auto"},
    ]
    assert clipboard_content({"text": "plain text"}, tmp_path) == "plain text"
    assert len(list(tmp_path.iterdir())) == 1


def test_image_budget_does_not_count_base64_as_plain_text():
    payload = {
        "input": [
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": "inspect"},
                    {"type": "input_image", "image_url": "data:image/png;base64," + "A" * 1_000_000},
                ],
            }
        ]
    }
    before = json.dumps(payload)
    budget = estimate_payload(payload)
    assert 2048 <= budget["tokens"] < 2200
    assert budget["approximate"] and budget["method"] == "image-estimate"
    assert json.dumps(payload) == before


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS pasteboard")
@pytest.mark.parametrize(("kind",), [("png",), ("tiff",), ("text",), ("empty",)])  # noqa: PT006
def test_native_clipboard_image_on_private_pasteboard(kind):
    script = SCRIPT.replace("$.NSPasteboard.generalPasteboard", "$.NSPasteboard.pasteboardWithUniqueName")
    data = f"$.NSData.alloc.initWithBase64EncodedStringOptions('{PNG}', 0)"
    seed = {
        "png": f"board.setDataForType({data}, 'public.png');",
        "tiff": f"board.setDataForType($.NSBitmapImageRep.imageRepWithData({data}).representationUsingTypeProperties(0, $({{}})), 'public.tiff');",
        "text": "board.setStringForType('hello', 'public.utf8-plain-text');",
        "empty": "",
    }[kind]
    script = script.replace("var image =", seed + "\nvar image =", 1)
    result = subprocess.run(
        ["/usr/bin/osascript", "-l", "JavaScript", "-e", script], capture_output=True, text=True, timeout=5
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    if kind in {"png", "tiff"}:
        assert base64.b64decode(payload["image"]).startswith(b"\x89PNG\r\n\x1a\n")
    else:
        assert payload == {"text": "hello" if kind == "text" else ""}


def test_followup_image_and_missing_attachment(tmp_path):
    from litecode_agent.agents.interactive import InteractiveAgent
    from litecode_agent.environments.local import LocalEnvironment
    from litecode_agent.models.test_models import DeterministicModel, make_output
    from litecode_agent.terminal.screen import screen_prompt

    marker = clipboard_content({"image": PNG}, tmp_path)
    agent = InteractiveAgent(
        DeterministicModel(outputs=[make_output("one", []), make_output("two", [])]),
        LocalEnvironment(cwd=str(tmp_path)),
        system_template="s",
        instance_template="{{task}}",
        memory={"enabled": True},
    )
    answers = iter(["followup " + marker, ""])
    token = screen_prompt.set(lambda *args, **kwargs: next(answers))
    try:
        agent.run("first")
    finally:
        screen_prompt.reset(token)
    model = OpenAIResponseModel(model_name="gpt-6-sol")
    wire = model._prepare_messages_for_api(agent.context_messages())
    assert str(wire).count("input_image") == 1 and PNG in str(wire)
    unregistered = tmp_path / "other.png"
    unregistered.write_bytes(base64.b64decode(PNG))
    assert PNG not in str(model.format_message(role="user", content=f"[Attached image: {unregistered.resolve()}]"))
    next(tmp_path.glob("clipboard-*.png")).unlink()
    assert "unavailable" in str(model.format_message(role="user", content=marker))
    assert PNG in str(agent.context_messages())
