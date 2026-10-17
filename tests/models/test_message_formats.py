import json

import pytest

from litecode_agent.models.utils.message_formats import chat_messages, response_items


@pytest.mark.parametrize(("typed",), [(False,), (True,)])  # noqa: PT006
def test_image_history_roundtrip_keeps_detail_and_original_history(typed):
    original = [{"role": "user", "content": [
        {"type": "text", "text": "inspect"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,abc", "detail": "high"}},
    ]}]
    if typed:
        original[0]["type"] = "message"
    before = json.dumps(original)
    responses = response_items(original)
    assert responses[0]["content"] == [
        {"type": "input_text", "text": "inspect"},
        {"type": "input_image", "image_url": "data:image/png;base64,abc", "detail": "high"},
    ]
    assert chat_messages(responses)[0]["content"] == original[0]["content"]
    assert json.dumps(original) == before


def test_file_image_conversion_is_rejected_before_switching_to_chat():
    with pytest.raises(ValueError, match="file IDs"):
        chat_messages([{"type": "message", "role": "user", "content": [{"type": "input_image", "file_id": "file_one"}]}])
