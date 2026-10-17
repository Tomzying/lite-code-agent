"""Shared model limits; registry lookups never require a provider request."""

from dataclasses import dataclass, replace

import litellm


@dataclass(frozen=True)
class ModelCapabilities:
    context_window: int
    max_input_tokens: int
    max_output_tokens: int
    source: str


# Official snapshot specifications, verified 2026-10-15:
# https://developers.openai.com/api/docs/models/<model-id>
OFFICIAL_LIMITS = {
    f"openai/{name}": (1_050_000, 922_000, 128_000)
    for name in ("gpt-6-sol", "gpt-6.1-sol", "gpt-5.6-sol", "gpt-6-astra", "gpt-6-luna", "gpt-5.6-terra", "gpt-5.6-luna")
}


def lookup_capabilities(name: str) -> ModelCapabilities:
    for route in ("openrouter/", "requesty/", "portkey/"):
        name = name.removeprefix(route)
    official = name if "/" in name else f"openai/{name}"
    if official in OFFICIAL_LIMITS:
        return ModelCapabilities(*OFFICIAL_LIMITS[official], "official")
    names = [name, name.removeprefix("openai/")]
    if name == "deepseek/deepseek-flash":
        names.append("deepseek/deepseek-v4-flash")
    info = next((litellm.model_cost[key] for key in names if key in litellm.model_cost), {})
    context = info.get("context_window") or info.get("max_input_tokens") or info.get("max_tokens")
    if not isinstance(context, int) or context <= 0:
        return ModelCapabilities(64_000, 64_000, 16_384, "fallback")
    return ModelCapabilities(context, info.get("max_input_tokens") or context,
                             info.get("max_output_tokens") or min(16_384, context), "litellm")


def model_capabilities(config, reported: str | None = None) -> ModelCapabilities:
    name = getattr(config, "litellm_model_name_override", "") or config.model_name
    provider = getattr(config, "provider", "") or config.model_kwargs.get("custom_llm_provider", "") or name.rpartition("/")[0]
    limits = lookup_capabilities(name)
    if limits.source == "fallback" and provider and "/" not in name:
        limits = lookup_capabilities(f"{provider}/{name}")
    unknown = limits.source == "fallback"
    if unknown and config.max_output_tokens:
        limits = replace(limits, max_output_tokens=config.max_output_tokens)
    if config.context_window is not None:
        limits = replace(limits, context_window=config.context_window,
                         max_input_tokens=min(config.context_window, limits.max_input_tokens) if not unknown else config.context_window,
                         source="config")
    if config.max_input_tokens is not None:
        limits = replace(limits, max_input_tokens=config.max_input_tokens, source="config")
    if reported and reported != config.model_name:
        other = lookup_capabilities(reported)
        if other.source == "fallback" and provider and "/" not in reported:
            other = lookup_capabilities(f"{provider}/{reported}")
        if other.source != "fallback":
            limits = ModelCapabilities(min(limits.context_window, other.context_window),
                                       min(limits.max_input_tokens, other.max_input_tokens),
                                       min(limits.max_output_tokens, other.max_output_tokens),
                                       limits.source + "+response")
    return limits
