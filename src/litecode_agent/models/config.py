"""Shared adapter configuration, containing credential references only."""

import os
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

from litecode_agent.auth import AuthConfig


class BudgetModelConfig(BaseModel):
    context_window: int | None = Field(default=None, gt=0)
    max_input_tokens: int | None = Field(default=None, gt=0)
    max_output_tokens: int | None = Field(default=None, gt=0)
    model_kwargs: dict[str, Any] = {}

    @model_validator(mode="after")
    def normalize_output_limit(self):
        limits = [self.max_output_tokens, *(self.model_kwargs.get(key) for key in
                  ("max_tokens", "max_completion_tokens", "max_output_tokens"))]
        values = [value for value in limits if value is not None]
        if any(not isinstance(value, int) or isinstance(value, bool) or value <= 0 for value in values):
            raise ValueError("Output token limits must be positive integers")
        if len(set(values)) > 1:
            raise ValueError("Conflicting output limits; use model.max_output_tokens")
        if values:
            object.__setattr__(self, "max_output_tokens", values[0])
        if self.context_window and self.max_input_tokens and self.max_input_tokens > self.context_window:
            raise ValueError("max_input_tokens cannot exceed context_window")
        return self


class ModelConfig(BudgetModelConfig):
    model_name: str
    auth: AuthConfig | None = None
    api_key_env: str | None = None
    """Resolve a provider-specific credential at request time without serializing it."""
    """Model name. Highly recommended to include the provider in the model name, e.g., `anthropic/claude-sonnet-4-5-20250929`."""
    model_kwargs: dict[str, Any] = {}
    """Additional arguments passed to the API."""
    set_cache_control: Literal["default_end"] | None = None
    """Set explicit cache control markers, for example for Anthropic models"""
    cost_tracking: Literal["default", "ignore_errors"] = os.getenv("LITECODE_COST_TRACKING", "default")
    """Cost tracking mode for this model. Can be "default" or "ignore_errors" (ignore errors/missing cost info)"""
    format_error_template: str = "{{ error }}"
    """Template used when the LM's output is not in the expected format."""
    observation_template: str = (
        "{% if output.exception_info %}<exception>{{output.exception_info}}</exception>\n{% endif %}"
        "<returncode>{{output.returncode}}</returncode>\n<output>\n{{output.output}}</output>"
    )
    """Template used to render the observation after executing an action."""
    multimodal_regex: str = ""
    """Regex to extract multimodal content. Empty string disables multimodal processing."""

