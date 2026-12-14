"""Official OpenAI SDK adapter with independent, replaceable authentication."""

import time
from collections.abc import Callable
from urllib.parse import urlsplit

import openai
from pydantic import Field, model_validator

from litecode_agent.auth import AuthConfig, credential_provider
from litecode_agent.models.config import ModelConfig
from litecode_agent.models.responses import ResponsesFormat
from litecode_agent.models.runtime import ModelRuntime
from litecode_agent.models.utils.actions_toolcall_response import response_tool_specs
from litecode_agent.models.utils.openai_multimodal import expand_multimodal_content


class ResponseFailure(RuntimeError):
    def __init__(self, message: str, usage: dict | None = None):
        super().__init__(message)
        self.usage = usage


class OpenAIResponseConfig(ModelConfig):
    auth: AuthConfig = Field(default_factory=AuthConfig)
    base_url: str = "https://api.openai.com/v1"
    input_price_per_million: float | None = Field(default=None, ge=0)
    output_price_per_million: float | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def validate_auth(self):
        if {"api_key", "authorization", "default_headers", "extra_headers", "base_url", "api_base"} & self.model_kwargs.keys():
            raise ValueError("Use auth and base_url fields; credentials must not be stored in model_kwargs")
        if self.auth.type == "chatgpt" and self.base_url.rstrip("/") != "https://api.openai.com/v1":
            raise ValueError("ChatGPT credentials can only be sent to the official OpenAI API")
        parsed = urlsplit(self.base_url)
        if parsed.username or parsed.password or parsed.query or parsed.fragment:
            raise ValueError("base_url must not contain credentials, a query or a fragment")
        return self


class OpenAIResponseModel(ResponsesFormat, ModelRuntime):
    provider = "openai"
    abort_exceptions = [openai.BadRequestError, openai.AuthenticationError, openai.PermissionDeniedError,
                        openai.NotFoundError, openai.UnprocessableEntityError, ValueError, TypeError,
                        ResponseFailure, KeyboardInterrupt]

    def __init__(self, **kwargs):
        super().__init__()
        self.config = OpenAIResponseConfig(**kwargs)
        if self.config.api_key_env and self.config.auth.type == "api_key":
            self.config.auth.api_key_env = self.config.api_key_env
        self.credentials = credential_provider(self.config.auth)
        self.text_preview: Callable[[str], None] | None = None

    @property
    def cost_known(self) -> bool:
        return self.config.auth.type != "chatgpt" and self.config.input_price_per_million is not None and self.config.output_price_per_million is not None

    @staticmethod
    def connection_config(base_url: str, auth: AuthConfig, model_kwargs: dict) -> dict:
        return {"base_url": base_url, "auth": auth.model_dump(), "model_kwargs": model_kwargs}

    def _query(self, messages: list[dict], *, tools=None, **kwargs):
        preview = self.text_preview if getattr(self, "_request_purpose", "task") == "task" else None
        if preview:
            preview("")
        options = self.request_options(kwargs)
        options.pop("num_retries", None)
        options.pop("drop_params", None)
        timeout = options.pop("timeout", 60)
        if self.config.auth.type == "chatgpt":
            options.update(store=False, stream=True)
        if options.get("store") is False:
            options["include"] = list(dict.fromkeys([*(options.get("include") or []), "reasoning.encrypted_content"]))
        streaming = options.pop("stream", False)
        deadline = time.monotonic() + timeout
        token = self.credentials.resolve().token.get_secret_value()
        if time.monotonic() >= deadline:
            raise ResponseFailure("Credential resolution exceeded the request deadline")
        with openai.OpenAI(api_key=token, base_url=self.config.base_url,
                           max_retries=0, timeout=deadline - time.monotonic()) as client:
            response = client.responses.create(model=self.config.model_name.removeprefix("openai/"), input=messages,
                                               tools=response_tool_specs(tools), stream=streaming, **options)
            if not streaming:
                return response
            completed_items = {}
            with response as events:
                for event in events:
                    if self.interrupt_check:
                        self.interrupt_check()
                    if time.monotonic() >= deadline:
                        raise ResponseFailure("Responses stream exceeded the request deadline")
                    if event.type == "response.output_text.delta" and preview:
                        preview(event.delta)
                    if event.type == "response.output_item.done":
                        completed_items[event.output_index] = event.item
                    if event.type in {"response.completed", "response.incomplete"}:
                        return event.response.model_copy(update={"output": [completed_items[index] for index in sorted(completed_items)]}) if not event.response.output and completed_items else event.response
                    if event.type == "response.failed":
                        code = event.response.error.code if event.response.error else "unknown_error"
                        raise ResponseFailure(f"Responses request failed: {code}. Manage usage: https://chatgpt.com/settings/usage",
                                              event.response.usage.model_dump() if event.response.usage else None)
                    if event.type == "error":
                        raise ResponseFailure("Responses stream returned an error")
            raise ResponseFailure("Responses stream ended without a terminal response")

    def context_window_error(self, error: Exception) -> bool:
        return isinstance(error, openai.BadRequestError) and error.code in {"context_length_exceeded", "context_window_exceeded"}

    def _calculate_cost(self, response) -> dict:
        if not self.cost_known:
            return {"cost": 0.0, "cost_usd": None, "cost_known": False,
                    "cost_source": "chatgpt_plan" if self.config.auth.type == "chatgpt" else "unknown"}
        usage = response.usage
        if usage is None or usage.input_tokens is None or usage.output_tokens is None:
            return {"cost": 0.0, "cost_usd": None, "cost_known": False, "cost_source": "missing_usage"}
        cost = (usage.input_tokens * self.config.input_price_per_million
                + usage.output_tokens * self.config.output_price_per_million) / 1_000_000
        return {"cost": cost, "cost_usd": cost, "cost_known": True, "cost_source": "configured_price_estimate"}

    def format_message(self, **kwargs) -> dict:
        return expand_multimodal_content(kwargs, pattern=self.config.multimodal_regex)

