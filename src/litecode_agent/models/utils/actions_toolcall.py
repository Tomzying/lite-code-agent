"""Parse actions & format observations with toolcalls"""

import json
import re
import time
from collections.abc import Iterable

from jinja2 import StrictUndefined, Template

from litecode_agent.exceptions import FormatError, OutputTruncated
from litecode_agent.models.utils.openai_multimodal import expand_multimodal_content
from litecode_agent.tools import Tool, tool_spec
from litecode_agent.tools.bash import BashTool

BASH_TOOL = tool_spec(BashTool())
"""Tool set of a model queried without an explicit registry. Derived from `BashTool`, never hand-written."""


def chat_tool_specs(tools: Iterable[Tool] | None = None) -> list[dict]:
    """Chat completions tool specs for the agent's tools."""
    return [tool_spec(tool) for tool in tools] if tools is not None else [BASH_TOOL]


def render_format_error(format_error_template: str, error: str, *, has_tool_calls: bool = True, **template_vars) -> str:
    """Render the template that tells the LM how it broke the tool protocol.

    Shared by both toolcall parsers and by the agent (only the agent knows which tools exist), so a
    project configures a single format error template no matter which layer rejects the call.
    """
    return Template(format_error_template, undefined=StrictUndefined).render(
        **{"actions": [], **template_vars, "error": error, "has_tool_calls": has_tool_calls}
    )


def _format_error_message(error_text: str) -> dict:
    return {"role": "user", "content": error_text, "extra": {"interrupt_type": "FormatError"}}


def has_text_tool_call(content: str) -> bool:
    if not isinstance(content, str):
        return False
    text = re.sub(r"```.*?```", "", content, flags=re.DOTALL)
    return bool(
        re.search(
            r"(?:^|\n)\s*(?:<tool_call>\s*)?<function=[\w.:-]+>.*</function>\s*(?:</tool_call>)?\s*$",
            text,
            re.DOTALL,
        )
    )


TEXT_TOOL_CALL_ERROR = (
    "A tool invocation was written as XML in ordinary text. No tools were executed. "
    "Resend it through the API's structured tool call mechanism using the supplied tool schemas; "
    "do not print <function=...> or <tool_call> tags."
)


def append_tool_metadata(content: str, output: dict) -> str:
    if not (metadata := output.get("extra")):
        return content
    return f"{content}\n<tool_metadata>\n{json.dumps(metadata, ensure_ascii=False, default=str)}\n</tool_metadata>"


def parse_toolcall_actions(
    tool_calls: list, *, format_error_template: str, template_kwargs: dict | None = None, content: str = ""
) -> list[dict]:
    """Normalize tool calls into json-serializable action dicts (see `ToolCall.from_action`).

    Only response *format* problems are decided here: no tool call at all, or arguments that are not
    a JSON object. Which tools exist and which arguments they need is the `ToolRegistry`'s call, so
    the model layer never has to know the agent's tool set.

    ``template_kwargs`` are extra variables exposed to ``format_error_template`` (e.g.
    ``{"finish_reason": ...}`` so a template can distinguish a real format mistake from a
    ``max_tokens`` truncation).
    """
    template_kwargs = template_kwargs or {}
    if (template_kwargs or {}).get("finish_reason") == "length":
        message = _format_error_message("Model output was truncated. No tools were executed.")
        message["extra"]["interrupt_type"] = "OutputTruncated"
        raise OutputTruncated(message)
    if not tool_calls:
        if has_text_tool_call(content):
            raise FormatError(
                _format_error_message(
                    render_format_error(
                        format_error_template,
                        TEXT_TOOL_CALL_ERROR,
                        has_tool_calls=False,
                        **template_kwargs,
                    )
                )
            )
        if (
            isinstance(content, str)
            and content.strip()
            and template_kwargs.get("finish_reason") in ("stop", "completed")
        ):
            return []
        raise FormatError(
            _format_error_message(
                render_format_error(
                    format_error_template,
                    "No tool calls found in the response. Use one of the available tools to make progress.",
                    has_tool_calls=False,
                    **template_kwargs,
                )
            )
        )
    actions = []
    for tool_call in tool_calls:
        error_msg = ""
        arguments = {}
        try:
            arguments = json.loads(tool_call.function.arguments or "{}")
        except Exception as e:
            error_msg = f"Error parsing tool call arguments: {e}."
        if not error_msg and not isinstance(arguments, dict):
            error_msg = f"Tool call arguments must be a JSON object, got {type(arguments).__name__}."
        if error_msg:
            raise FormatError(
                _format_error_message(render_format_error(format_error_template, error_msg, **template_kwargs))
            )
        actions.append({"tool_call_id": tool_call.id, "name": tool_call.function.name, "arguments": arguments})
    return actions


def format_toolcall_observation_messages(
    *,
    actions: list[dict],
    outputs: list[dict],
    observation_template: str,
    template_vars: dict | None = None,
    multimodal_regex: str = "",
) -> list[dict]:
    """Format execution outputs into tool result messages."""
    not_executed = {"output": "", "returncode": -1, "exception_info": "action was not executed"}
    padded_outputs = outputs + [not_executed] * (len(actions) - len(outputs))
    results = []
    for action, output in zip(actions, padded_outputs):
        content = Template(observation_template, undefined=StrictUndefined).render(
            output=output, **(template_vars or {})
        )
        content = append_tool_metadata(content, output)
        msg = {
            "content": content,
            "extra": {
                "raw_output": output.get("output", ""),
                "returncode": output.get("returncode"),
                "timestamp": time.time(),
                "exception_info": output.get("exception_info"),
                **output.get("extra", {}),
            },
        }
        if "tool_call_id" in action:
            msg["tool_call_id"] = action["tool_call_id"]
            msg["role"] = "tool"
        else:
            msg["role"] = "user"  # human issued commands
        if multimodal_regex:
            msg = expand_multimodal_content(msg, pattern=multimodal_regex)
        results.append(msg)
    return results
