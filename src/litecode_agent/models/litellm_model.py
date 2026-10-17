import json
import logging
import os
from collections.abc import Callable
from difflib import get_close_matches
from pathlib import Path
from urllib.parse import urlparse

import litellm

from litecode_agent.auth import AuthConfig, credential_provider
from litecode_agent.exceptions import InterruptAgentFlow
from litecode_agent.models.config import ModelConfig
from litecode_agent.models.runtime import ModelRuntime
from litecode_agent.models.utils.actions_toolcall import (
    chat_tool_specs,
    format_toolcall_observation_messages,
    parse_toolcall_actions,
)
from litecode_agent.models.utils.anthropic_utils import _reorder_anthropic_thinking_blocks
from litecode_agent.models.utils.cache_control import set_cache_control
from litecode_agent.models.utils.message_formats import chat_messages
from litecode_agent.models.utils.openai_multimodal import expand_multimodal_content
from litecode_agent.tools import Tools

logger = logging.getLogger("litecode_agent.models.litellm")


class LitellmModelConfig(ModelConfig):
    litellm_model_registry: Path | str | None = os.getenv("LITELLM_MODEL_REGISTRY_PATH")
    """Model registry for cost tracking and model metadata. See the local model guide (https://mini-swe-agent.com/latest/models/local_models/) for more details."""


class LitellmModel(ModelRuntime):
    abort_exceptions: list[type[Exception]] = [
        litellm.exceptions.BadRequestError,
        InterruptAgentFlow,
        litellm.exceptions.UnsupportedParamsError,
        litellm.exceptions.NotFoundError,
        litellm.exceptions.PermissionDeniedError,
        litellm.exceptions.ContextWindowExceededError,
        litellm.exceptions.AuthenticationError,
        KeyboardInterrupt,
    ]

    def __init__(self, *, config_class: Callable = LitellmModelConfig, **kwargs):
        self.config = config_class(**kwargs)
        if self.config.auth and self.config.auth.type != "api_key":
            raise ValueError("ChatGPT plan authentication requires the openai_response adapter")
        super().__init__()
        if self.config.litellm_model_registry and Path(self.config.litellm_model_registry).is_file():
            litellm.utils.register_model(json.loads(Path(self.config.litellm_model_registry).read_text()))

    @property
    def provider(self) -> str:
        if "/" in self.config.model_name:
            return self.config.model_name.split("/", 1)[0]
        return next((provider for provider, names in litellm.models_by_provider.items()
                     if self.config.model_name in names), "unknown")

    def validate_model_name(self) -> None:
        name = self.config.model_name
        if not name.startswith("deepseek/"):
            return
        base = self.config.model_kwargs.get("api_base") or "https://api.deepseek.com"
        if urlparse(base).hostname != "api.deepseek.com":
            return
        names = {key for key in litellm.model_cost if key.startswith("deepseek/")}
        names.add("deepseek/deepseek-flash")
        if name not in names:
            suggestion = get_close_matches(name, sorted(names), n=1)
            hint = f" Did you mean {suggestion[0]}?" if suggestion else " Check the provider's model ID."
            raise ValueError(f"Unknown DeepSeek model: {name}.{hint}")

    def _query(self, messages: list[dict[str, str]], *, tools: Tools | None = None, **kwargs):
        try:
            return litellm.completion(
                model=self.config.model_name,
                messages=messages,
                tools=chat_tool_specs(tools),
                **({"timeout": 60} | self.request_options(kwargs) | self.credential_options() | {"num_retries": 0}),
            )
        except litellm.exceptions.AuthenticationError as e:
            e.message += " You can permanently set your API key with `litecode-extra config set KEY VALUE`."
            raise e

    @staticmethod
    def connection_config(base_url: str, auth: AuthConfig, model_kwargs: dict) -> dict:
        return {"auth": auth.model_dump(), "api_key_env": auth.api_key_env,
                "model_kwargs": model_kwargs | {"api_base": base_url}}

    def credential_options(self) -> dict:
        if self.config.auth:
            if self.config.auth.type != "api_key":
                raise ValueError("ChatGPT plan authentication requires the openai_response adapter")
            return {"api_key": credential_provider(self.config.auth).resolve().token.get_secret_value()}
        return {"api_key": os.environ[self.config.api_key_env]} if self.config.api_key_env else {}

    def _prepare_messages_for_api(self, messages: list[dict]) -> list[dict]:
        prepared = chat_messages(messages)
        prepared = _reorder_anthropic_thinking_blocks(prepared)
        return set_cache_control(prepared, mode=self.config.set_cache_control)

    def _response_message(self, response) -> dict:
        return response.choices[0].message.model_dump() | {"extra": {"response": response.model_dump(mode="json")}}

    def _calculate_cost(self, response) -> dict:
        try:
            cost_model = self.config.model_name
            if cost_model == "deepseek/deepseek-flash" and cost_model not in litellm.model_cost:
                cost_model = "deepseek/deepseek-v4-flash"
            cost = litellm.cost_calculator.completion_cost(response, model=cost_model)
            if cost <= 0.0:
                raise ValueError(f"Cost must be > 0.0, got {cost}")
        except Exception as e:
            if self.config.cost_tracking != "ignore_errors":
                msg = (
                    f"Error calculating cost for model {self.config.model_name}: {e}, perhaps it's not registered? "
                    "You can ignore this issue from your config file with cost_tracking: 'ignore_errors' or "
                    "globally with export LITECODE_COST_TRACKING='ignore_errors'. "
                    "Alternatively check the 'Cost tracking' section in the documentation at "
                    "https://klieret.short.gy/mini-local-models. "
                    " Still stuck? Please open a github issue at https://github.com/SWE-agent/mini-swe-agent/issues/new/choose!"
                )
                logger.critical(msg)
                raise RuntimeError(msg) from e
            return {"cost": 0.0, "cost_known": False, "cost_usd": None, "cost_source": "unknown"}
        return {"cost": cost}

    def _parse_actions(self, response) -> list[dict]:
        """Parse tool calls from the response. Raises FormatError if unknown tool."""
        tool_calls = response.choices[0].message.tool_calls or []
        return parse_toolcall_actions(
            tool_calls,
            format_error_template=self.config.format_error_template,
            template_kwargs={"finish_reason": response.choices[0].finish_reason},
            content=response.choices[0].message.content or "",
        )

    def format_message(self, **kwargs) -> dict:
        return expand_multimodal_content(kwargs, pattern=self.config.multimodal_regex)

    def format_observation_messages(
        self, message: dict, outputs: list[dict], template_vars: dict | None = None
    ) -> list[dict]:
        """Format execution outputs into tool result messages."""
        actions = message.get("extra", {}).get("actions", [])
        return format_toolcall_observation_messages(
            actions=actions,
            outputs=outputs,
            observation_template=self.config.observation_template,
            template_vars=template_vars,
            multimodal_regex=self.config.multimodal_regex,
        )

