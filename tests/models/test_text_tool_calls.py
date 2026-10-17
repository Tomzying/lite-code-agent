import pytest

from litecode_agent.exceptions import FormatError
from litecode_agent.models.utils.actions_toolcall import parse_toolcall_actions
from litecode_agent.models.utils.actions_toolcall_response import parse_toolcall_actions_response
from litecode_agent.models.utils.content_string import get_content_string


@pytest.mark.parametrize(
    ("text", "rejected"),
    [
        ("Let me inspect it.\n<function=read_file><parameter=path>a</parameter></function></tool_call>", True),
        ("Here is an XML example:\n```xml\n<function=read_file></function>\n```", False),
        ("Hello. No changes are needed.", False),
    ],
)
def test_both_protocols_distinguish_text_invocations_from_explanations(text, rejected):
    def chat():
        return parse_toolcall_actions(
            [], content=text, format_error_template="{{error}}", template_kwargs={"finish_reason": "stop"}
        )

    def responses():
        return parse_toolcall_actions_response(
            [{"type": "message", "content": [{"type": "output_text", "text": text}]}],
            format_error_template="{{error}}",
            template_kwargs={"finish_reason": "completed"},
        )

    for parse in (chat, responses):
        if rejected:
            with pytest.raises(FormatError) as error:
                parse()
            assert "structured tool call" in get_content_string(error.value.messages[0])
        else:
            assert parse() == []
