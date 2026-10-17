import os

import pytest
from pydantic import ValidationError

from litecode_agent.agents.default import DefaultAgent
from litecode_agent.environments.local import LocalEnvironment
from litecode_agent.memory import MemoryConfig
from litecode_agent.models.capabilities import lookup_capabilities, model_capabilities
from litecode_agent.models.config import ModelConfig
from litecode_agent.models.extra.roulette import InterleavingModel, RouletteModel
from litecode_agent.models.litellm_model import LitellmModel
from litecode_agent.models.litellm_response_model import LitellmResponseModel
from litecode_agent.models.litellm_textbased_model import LitellmTextbasedModel
from litecode_agent.models.openai_response_model import OpenAIResponseModel
from litecode_agent.models.openrouter_model import OpenRouterModel
from litecode_agent.models.openrouter_response_model import OpenRouterResponseModel
from litecode_agent.models.openrouter_textbased_model import OpenRouterTextbasedModel
from litecode_agent.models.portkey_model import PortkeyModel, PortkeyModelConfig
from litecode_agent.models.portkey_response_model import PortkeyResponseAPIModel
from litecode_agent.models.requesty_model import RequestyModel
from litecode_agent.models.test_models import (
    DeterministicModel,
    DeterministicResponseAPIToolcallModel,
    DeterministicToolcallModel,
)
from litecode_agent.tools import ToolRegistry

ADAPTERS = [OpenAIResponseModel, LitellmModel, LitellmResponseModel, LitellmTextbasedModel,
            OpenRouterModel, OpenRouterResponseModel, OpenRouterTextbasedModel, RequestyModel,
            PortkeyModel, PortkeyResponseAPIModel]


@pytest.fixture
def portkey_key():
    original = os.environ.get("PORTKEY_API_KEY")
    os.environ["PORTKEY_API_KEY"] = "budget-test-key"
    try:
        yield
    finally:
        if original is None:
            os.environ.pop("PORTKEY_API_KEY", None)
        else:
            os.environ["PORTKEY_API_KEY"] = original


def agent(model, **memory):
    return DefaultAgent(model, LocalEnvironment(), tools=ToolRegistry([]), system_template="system",
                        instance_template="{{task}}", memory={"enabled": True, **memory})


@pytest.mark.parametrize(("adapter",), [(adapter,) for adapter in ADAPTERS])  # noqa: PT006
def test_all_provider_adapters_share_limits_and_canonical_output(adapter, portkey_key):
    model = adapter(model_name="openai/gpt-6-sol", max_output_tokens=32768)
    caps = model.model_capabilities()
    assert (caps.context_window, caps.max_input_tokens, caps.max_output_tokens, caps.source) == (1050000, 922000, 128000, "official")
    runtime = agent(model)
    assert runtime.input_budget() == runtime.compaction_threshold() == 922000
    assert runtime.generation_limit() == 32768
    assert runtime.summary_output_limit() == 13107
    request = model.request_options(runtime.generation_options(runtime.input_budget()))
    output = request["max_output_tokens"] if model.budget_style == "responses" else request["max_tokens"]
    assert runtime.input_budget() + output + 4096 <= 1050000 and output <= 32768
    limited = agent(model, max_tokens=200000)
    assert limited.input_budget() == limited.compaction_threshold() == 922000
    assert "max_tokens" not in limited.serialize()["info"]["config"]["agent"]["memory"]
    assert limited.budget_config().max_tokens == caps.context_window
    model.remember_response_model({"model": "gpt-4"})
    assert model.context_capacity() == 8192 and model.output_capacity() == 4096
    saved = model.serialize()
    saved["info"]["config"]["model"]["max_output_tokens"] = None
    saved["info"]["config"]["model"]["model_kwargs"]["max_tokens"] = 32768
    restored = adapter(model_name="openai/gpt-6-sol", max_output_tokens=32768)
    restored.restore_capabilities(saved)
    assert restored.context_capacity() == 8192
    switched = adapter(model_name="openai/gpt-6.1-sol", max_output_tokens=32768)
    switched.restore_capabilities(saved)
    assert switched.context_capacity() == 1050000


@pytest.mark.parametrize(("adapter",), [(adapter,) for adapter in ADAPTERS])  # noqa: PT006
def test_legacy_output_configuration_and_conflicts(adapter, portkey_key):
    model = adapter(model_name="openai/gpt-6-sol", model_kwargs={"max_tokens": 32768})
    assert model.config.max_output_tokens == 32768
    assert model.request_options({"max_output_tokens": 512}) == model.output_limit_options(512)
    model._summary_mode = True
    assert model.request_options({"max_output_tokens": 1024}) == model.output_limit_options(1024)
    with pytest.raises(ValidationError, match="Conflicting output"):
        adapter(model_name="openai/gpt-6-sol", max_output_tokens=1024, model_kwargs={"max_tokens": 32768})


def test_unknown_explicit_overrides_response_identity_and_small_models():
    assert lookup_capabilities("unknown-model").source == "fallback"
    assert lookup_capabilities("openrouter/openai/gpt-6-sol").context_window == 1050000
    unknown = ModelConfig(model_name="unknown-model")
    assert model_capabilities(unknown, "gpt-6-sol").context_window == 64000
    known = ModelConfig(model_name="openai/gpt-6-sol")
    assert model_capabilities(known, "gpt-4").context_window == 8192
    routed = PortkeyModelConfig(model_name="deepseek-v4-pro", provider="deepseek")
    assert model_capabilities(routed).context_window == 1000000
    assert model_capabilities(routed, "deepseek-v4-flash").source == "litellm+response"
    custom = OpenAIResponseModel(model_name="unknown-model", context_window=128000, max_input_tokens=100000, max_output_tokens=12000)
    assert agent(custom).input_budget() == 100000 and custom.output_capacity() == 12000
    small = agent(LitellmModel(model_name="openai/gpt-6-sol", context_window=8000, max_input_tokens=5000, max_output_tokens=1000))
    assert small.input_budget() == 5000 and small.generation_options(5000) == {"max_tokens": 1000}
    with pytest.raises(ValidationError, match="cannot exceed"):
        ModelConfig(model_name="x", context_window=8000, max_input_tokens=9000)


def test_switching_models_recalculates_budget_immediately():
    from litecode_agent.agents.interactive import InteractiveAgent

    runtime = InteractiveAgent(OpenAIResponseModel(model_name="gpt-6-sol"), LocalEnvironment(), tools=ToolRegistry([]),
                               system_template="system", instance_template="{{task}}", memory={"max_tokens": 64000}, model_options={
                                   "small": {"model_class": "openai_response", "model_name": "gpt-4"},
                                   "large": {"model_class": "openai_response", "model_name": "gpt-6-sol"},
                               })
    assert runtime.input_budget() == 922000
    assert runtime.handle_command("/model small") == "/model" and runtime.input_budget() < 8192
    assert runtime.handle_command("/model large") == "/model" and runtime.input_budget() == 922000


@pytest.mark.parametrize(("memory",), [({"max_tokens": 1000},), (MemoryConfig(max_tokens=64000),)])  # noqa: PT006
def test_legacy_memory_ceiling_is_discarded_without_mutating_settings(memory):
    runtime = DefaultAgent(OpenAIResponseModel(model_name="gpt-6-sol"), LocalEnvironment(),
                           tools=ToolRegistry([]), system_template="system", instance_template="{{task}}", memory=memory)
    assert runtime.input_budget() == 922000 and runtime.budget_config().max_tokens == 1050000
    assert "max_tokens" not in runtime.serialize()["info"]["config"]["agent"]["memory"]
    assert (memory == {"max_tokens": 1000}) if isinstance(memory, dict) else (memory.max_tokens == 64000)


@pytest.mark.parametrize(("adapter",), [(DeterministicModel,), (DeterministicToolcallModel,), (DeterministicResponseAPIToolcallModel,)])  # noqa: PT006
def test_deterministic_adapters_use_explicit_budget_without_consuming_outputs(adapter):
    model = adapter(outputs=[], context_window=8000, max_input_tokens=6000, max_output_tokens=1000)
    assert agent(model).input_budget() == 6000 and model.current_index == -1


@pytest.mark.parametrize(("adapter",), [(RouletteModel,), (InterleavingModel,)])  # noqa: PT006
def test_composite_adapters_use_smallest_member_limits(adapter):
    model = adapter(model_kwargs=[
        {"model_class": "openai_response", "model_name": "gpt-6-sol"},
        {"model_class": "openai_response", "model_name": "gpt-4"},
    ])
    assert model.context_capacity() == 8192 and model.output_capacity() == 4096
    assert model.input_capacity() == 8192 and model.generation_limit() == 4096
    assert model.request_budget([{"role": "user", "content": "hello"}], ToolRegistry([]))["tokens"] > 0
    assert model._n_calls == 0
