from unittest.mock import MagicMock

import pytest

from litecode_agent.exceptions import FormatError, OutputTruncated
from litecode_agent.models.utils.actions_toolcall import (
    BASH_TOOL,
    chat_tool_specs,
    format_toolcall_observation_messages,
    parse_toolcall_actions,
)


def _tool_call(name: str, arguments: str, id: str = "call_1") -> MagicMock:
    tool_call = MagicMock()
    tool_call.function.name = name
    tool_call.function.arguments = arguments
    tool_call.id = id
    return tool_call


class TestParseToolcallActions:
    def test_complete_text_without_tools_is_an_answer(self):
        assert (
            parse_toolcall_actions(
                [],
                format_error_template="{{ error }}",
                content="你好，我是 LiteCode。",
                template_kwargs={"finish_reason": "stop"},
            )
            == []
        )

    def test_truncated_text_without_tools_is_still_an_error(self):
        with pytest.raises(OutputTruncated):
            parse_toolcall_actions(
                [],
                format_error_template="{{ error }}",
                content="unfinished",
                template_kwargs={"finish_reason": "length"},
            )

    def test_empty_tool_calls_raises_format_error(self):
        with pytest.raises(FormatError) as exc_info:
            parse_toolcall_actions([], format_error_template="{{ error }}")
        assert "No tool calls found" in exc_info.value.messages[0]["content"]

    def test_none_tool_calls_raises_format_error(self):
        with pytest.raises(FormatError) as exc_info:
            parse_toolcall_actions(None, format_error_template="{{ error }}")
        assert "No tool calls found" in exc_info.value.messages[0]["content"]

    def test_template_kwargs_exposed_to_format_error_template(self):
        template = "{% if finish_reason == 'length' %}cut off{% else %}{{ error }}{% endif %}"
        # no-tool-call path
        with pytest.raises(OutputTruncated) as exc:
            parse_toolcall_actions([], format_error_template=template, template_kwargs={"finish_reason": "length"})
        assert exc.value.messages[0]["content"] == "Model output was truncated. No tools were executed."
        # bad-arguments path
        with pytest.raises(OutputTruncated) as exc:
            parse_toolcall_actions(
                [_tool_call("bash", "{not json")],
                format_error_template=template,
                template_kwargs={"finish_reason": "length"},
            )
        assert exc.value.messages[0]["content"] == "Model output was truncated. No tools were executed."

    def test_valid_bash_tool_call(self):
        assert parse_toolcall_actions(
            [_tool_call("bash", '{"command": "echo hello"}', "call_123")], format_error_template="{{ error }}"
        ) == [{"tool_call_id": "call_123", "name": "bash", "arguments": {"command": "echo hello"}}]

    def test_multiple_valid_tool_calls(self):
        result = parse_toolcall_actions(
            [_tool_call("bash", f'{{"command": "cmd{i}"}}', f"call_{i}") for i in range(3)],
            format_error_template="{{ error }}",
        )
        assert len(result) == 3
        assert result[0] == {"tool_call_id": "call_0", "name": "bash", "arguments": {"command": "cmd0"}}
        assert result[2] == {"tool_call_id": "call_2", "name": "bash", "arguments": {"command": "cmd2"}}

    def test_unknown_tool_is_normalized_not_rejected(self):
        """Which tools exist is the registry's business, so the parser only normalizes the name."""
        assert parse_toolcall_actions(
            [_tool_call("raed_file", '{"path": "x.py"}')], format_error_template="{{ error }}"
        ) == [{"tool_call_id": "call_1", "name": "raed_file", "arguments": {"path": "x.py"}}]

    def test_missing_argument_is_normalized_not_rejected(self):
        """Argument validation belongs to the tool's schema, not to response parsing."""
        assert parse_toolcall_actions(
            [_tool_call("bash", '{"other_arg": "v"}')], format_error_template="{{ error }}"
        ) == [{"tool_call_id": "call_1", "name": "bash", "arguments": {"other_arg": "v"}}]

    def test_invalid_json_raises_format_error(self):
        with pytest.raises(FormatError) as exc_info:
            parse_toolcall_actions([_tool_call("bash", "not valid json")], format_error_template="{{ error }}")
        assert "Error parsing tool call arguments" in exc_info.value.messages[0]["content"]

    def test_non_object_arguments_raise_format_error(self):
        with pytest.raises(FormatError) as exc_info:
            parse_toolcall_actions([_tool_call("bash", '["echo hi"]')], format_error_template="{{ error }}")
        assert "must be a JSON object, got list" in exc_info.value.messages[0]["content"]

    def test_missing_arguments_default_to_empty_object(self):
        assert parse_toolcall_actions([_tool_call("bash", "")], format_error_template="{{ error }}") == [
            {"tool_call_id": "call_1", "name": "bash", "arguments": {}}
        ]


class TestFormatToolcallObservationMessages:
    def test_basic_formatting(self):
        result = format_toolcall_observation_messages(
            actions=[{"tool_call_id": "call_1", "name": "bash", "arguments": {"command": "echo test"}}],
            outputs=[{"output": "test output", "returncode": 0}],
            observation_template="{{ output.output }}",
        )
        assert len(result) == 1
        assert result[0]["role"] == "tool"
        assert result[0]["tool_call_id"] == "call_1"
        assert result[0]["content"] == "test output"
        assert result[0]["extra"]["returncode"] == 0

    def test_multiple_outputs(self):
        result = format_toolcall_observation_messages(
            actions=[
                {"tool_call_id": "call_1", "name": "bash", "arguments": {"command": "cmd1"}},
                {"tool_call_id": "call_2", "name": "bash", "arguments": {"command": "cmd2"}},
            ],
            outputs=[{"output": "out1", "returncode": 0}, {"output": "out2", "returncode": 1}],
            observation_template="{{ output.output }}",
        )
        assert len(result) == 2
        assert result[0]["tool_call_id"] == "call_1"
        assert result[0]["content"] == "out1"
        assert result[1]["tool_call_id"] == "call_2"
        assert result[1]["content"] == "out2"

    def test_human_action_without_tool_call_id_becomes_user_message(self):
        result = format_toolcall_observation_messages(
            actions=[{"command": "ls"}],
            outputs=[{"output": "out", "returncode": 0}],
            observation_template="{{ output.output }}",
        )
        assert result[0]["role"] == "user"
        assert "tool_call_id" not in result[0]

    def test_with_template_vars(self):
        result = format_toolcall_observation_messages(
            actions=[{"tool_call_id": "call_1", "name": "bash", "arguments": {"command": "test"}}],
            outputs=[{"output": "result", "returncode": 0}],
            observation_template="{{ output.output }} - {{ custom_var }}",
            template_vars={"custom_var": "extra_info"},
        )
        assert result[0]["content"] == "result - extra_info"

    def test_exception_info_in_extra(self):
        result = format_toolcall_observation_messages(
            actions=[{"tool_call_id": "call_1", "name": "bash", "arguments": {"command": "test"}}],
            outputs=[{"output": "", "returncode": 1, "exception_info": "Error occurred", "extra": {"detail": "more"}}],
            observation_template="{{ output.output }}",
        )
        assert result[0]["extra"]["exception_info"] == "Error occurred"
        assert result[0]["extra"]["detail"] == "more"
        assert '<tool_metadata>\n{"detail": "more"}\n</tool_metadata>' in result[0]["content"]

    def test_missing_output_is_padded(self):
        result = format_toolcall_observation_messages(
            actions=[
                {"tool_call_id": "call_1", "name": "bash", "arguments": {"command": "cmd1"}},
                {"tool_call_id": "call_2", "name": "bash", "arguments": {"command": "cmd2"}},
            ],
            outputs=[{"output": "out1", "returncode": 0}],
            observation_template="{{ output.output }}",
        )
        assert [msg["tool_call_id"] for msg in result] == ["call_1", "call_2"]
        assert result[1]["extra"]["exception_info"] == "action was not executed"


class TestBashTool:
    def test_bash_tool_structure(self):
        assert BASH_TOOL["type"] == "function"
        assert BASH_TOOL["function"]["name"] == "bash"
        assert "command" in BASH_TOOL["function"]["parameters"]["properties"]
        assert "command" in BASH_TOOL["function"]["parameters"]["required"]

    def test_default_specs_are_the_single_bash_definition(self):
        assert chat_tool_specs() == [BASH_TOOL]
