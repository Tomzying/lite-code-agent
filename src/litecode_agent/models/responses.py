"""Responses wire format shared by independent SDK adapters."""

from litecode_agent.models.utils.actions_toolcall_response import (
    finish_reason_from_responses_api,
    format_toolcall_observation_messages,
    parse_toolcall_actions_response,
)
from litecode_agent.models.utils.message_formats import response_items


class ResponsesFormat:
    budget_style = "responses"

    def _prepare_messages_for_api(self, messages: list[dict]) -> list[dict]:
        return response_items(messages)

    def _response_message(self, response: dict) -> dict:
        return response.model_dump(mode="json") if hasattr(response, "model_dump") else dict(response)

    def _parse_actions(self, response) -> list[dict]:
        return parse_toolcall_actions_response(
            response.get("output", []) if isinstance(response, dict) else response.output,
            format_error_template=self.config.format_error_template,
            template_kwargs={"finish_reason": finish_reason_from_responses_api(response)},
        )

    def format_observation_messages(self, message: dict, outputs: list[dict], template_vars: dict | None = None) -> list[dict]:
        return format_toolcall_observation_messages(
            actions=message.get("extra", {}).get("actions", []), outputs=outputs,
            observation_template=self.config.observation_template, template_vars=template_vars,
            multimodal_regex=self.config.multimodal_regex,
        )
