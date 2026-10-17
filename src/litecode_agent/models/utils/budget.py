"""Optional request estimates and provider-specific output limits."""

import json
from copy import deepcopy

import litellm

from litecode_agent.models.capabilities import ModelCapabilities, model_capabilities
from litecode_agent.models.utils.actions_toolcall import chat_tool_specs
from litecode_agent.models.utils.actions_toolcall_response import response_tool_specs
from litecode_agent.models.utils.message_formats import chat_messages, response_items


def visible_messages(messages: list[dict]) -> list[dict]:
    return [{key: value for key, value in message.items() if key != "extra"} for message in messages]


def estimate_payload(payload: dict, model_name: str = "") -> dict:
    images = 0

    def text_input(value):
        nonlocal images
        if isinstance(value, dict):
            if value.get("type") in {"image_url", "input_image"}:
                images += 1
                return {"type": value["type"], "image_url": "<image>"}
            return {key: text_input(item) for key, item in value.items()}
        return [text_input(item) for item in value] if isinstance(value, list) else value

    text = json.dumps(text_input(payload), ensure_ascii=False, default=str)
    if model_name in litellm.model_cost and model_name.startswith(("gpt-", "openai/")):
        try:
            return {
                "tokens": litellm.token_counter(model=model_name, text=text) + images * 2048,
                "method": "image-estimate" if images else "tokenizer",
                "approximate": True,
            }
        except Exception:
            pass
    return {"tokens": max(1, (len(text.encode("utf-8")) + 1) // 2) + images * 2048,
            "method": "image-estimate" if images else "utf8-estimate", "approximate": True}


class RequestBudgetMixin:
    budget_style = "chat"

    def _prepare_messages_for_api(self, messages: list[dict]) -> list[dict]:
        return response_items(messages) if self.budget_style == "responses" else chat_messages(messages)

    def request_budget(self, messages: list[dict], tools=None) -> dict:
        prepared = self._prepare_messages_for_api(deepcopy(messages))
        key = "input" if self.budget_style == "responses" else "messages"
        payload = {key: prepared}
        if self.budget_style != "text":
            payload["tools"] = (
                response_tool_specs(tools) if self.budget_style == "responses" else chat_tool_specs(tools)
            )
        return estimate_payload(payload, self.config.model_name)

    def output_limit_options(self, tokens: int) -> dict:
        if self.budget_style == "responses":
            return {"max_output_tokens": tokens}
        key = "max_completion_tokens" if "max_completion_tokens" in self.config.model_kwargs else "max_tokens"
        return {key: tokens}

    def model_capabilities(self) -> ModelCapabilities:
        return model_capabilities(self.config, getattr(self, "response_model", None))

    def remember_response_model(self, response) -> None:
        name = response.get("model") if isinstance(response, dict) else getattr(response, "model", None)
        if isinstance(name, str) and name:
            self.response_model = name

    def restore_capabilities(self, state: dict) -> None:
        saved = state.get("info", {}).get("config", {})
        self.response_model = None

        def connection(config: dict) -> dict:
            return {key: config.get(key) for key in ("model_name", "auth", "api_key_env", "base_url", "provider", "litellm_model_name_override")} | {
                "options": {key: value for key, value in config.get("model_kwargs", {}).items()
                            if key in {"api_base", "base_url", "api_key", "custom_llm_provider", "default_headers", "extra_headers", "deployment_id", "api_version"}}
            }

        if connection(saved.get("model", {})) == connection(self.config.model_dump(mode="json")) and saved.get("model_type") == f"{type(self).__module__}.{type(self).__name__}":
            self.response_model = state.get("response_model") if isinstance(state.get("response_model"), str) else None

    def context_capacity(self) -> int | None:
        return self.model_capabilities().context_window

    def input_capacity(self) -> int:
        return self.model_capabilities().max_input_tokens

    def output_capacity(self) -> int | None:
        return self.model_capabilities().max_output_tokens

    def generation_limit(self, default: int = 16_384) -> int:
        return min(self.config.max_output_tokens or default, self.output_capacity())

    def request_options(self, overrides: dict) -> dict:
        keys = {"max_tokens", "max_completion_tokens", "max_output_tokens"}
        options = {key: value for key, value in self.config.model_kwargs.items() if key not in keys} | overrides
        limits = [options.pop(key) for key in ("max_tokens", "max_completion_tokens", "max_output_tokens") if key in options]
        independent = getattr(self, "_summary_mode", False) or getattr(self, "_request_purpose", "") in {"summary", "title"}
        ceiling = self.output_capacity() if independent else self.generation_limit()
        limit = min([ceiling, *limits]) if limits else ceiling
        return options | self.output_limit_options(limit)

    def query_summary(self, messages: list[dict], **kwargs) -> dict:
        self._summary_mode = True
        try:
            return self.query(messages, **kwargs)
        finally:
            self._summary_mode = False
