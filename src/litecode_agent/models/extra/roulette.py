import random

from pydantic import BaseModel

from litecode_agent import Model
from litecode_agent.models import get_model
from litecode_agent.models.capabilities import ModelCapabilities, lookup_capabilities
from litecode_agent.models.utils.budget import estimate_payload


class RouletteModelConfig(BaseModel):
    model_kwargs: list[dict]
    """The models to choose from"""
    model_name: str = "roulette"


class RouletteModel:
    def __init__(self, *, config_class: type = RouletteModelConfig, **kwargs):
        """This "meta"-model randomly selects one of the models at every call"""
        self.config = config_class(**kwargs)
        self.models = [get_model(config=config) for config in self.config.model_kwargs]
        if not self.models:
            raise ValueError("At least one model is required")
        self._n_calls = 0

    def model_capabilities(self) -> ModelCapabilities:
        limits = [model.model_capabilities() if callable(getattr(type(model), "model_capabilities", None))
                  else lookup_capabilities(model.config.model_name) for model in self.models]
        return ModelCapabilities(min(item.context_window for item in limits), min(item.max_input_tokens for item in limits),
                                 min(item.max_output_tokens for item in limits), "composite:" + ",".join(sorted({item.source for item in limits})))

    def context_capacity(self) -> int:
        return self.model_capabilities().context_window

    def input_capacity(self) -> int:
        return self.model_capabilities().max_input_tokens

    def output_capacity(self) -> int:
        return self.model_capabilities().max_output_tokens

    def generation_limit(self, default: int = 16_384) -> int:
        return min(model.generation_limit(default) if callable(getattr(type(model), "generation_limit", None))
                   else default for model in self.models)

    def output_limit_options(self, tokens: int) -> dict:
        return {"max_output_tokens": tokens}

    def request_budget(self, messages: list[dict], tools=None) -> dict:
        estimates = [model.request_budget(messages, tools) if callable(getattr(type(model), "request_budget", None))
                     else estimate_payload({"messages": messages}) for model in self.models]
        return max(estimates, key=lambda item: item["tokens"])

    def restore_capabilities(self, state: dict) -> None:
        if state.get("info", {}).get("config", {}).get("model") != self.config.model_dump(mode="json"):
            return
        for model, saved in zip(self.models, state.get("child_models", [])):
            if callable(getattr(type(model), "restore_capabilities", None)):
                model.restore_capabilities(saved)

    def get_template_vars(self, **kwargs) -> dict:
        return self.config.model_dump()

    def select_model(self) -> Model:
        return random.choice(self.models)

    def query(self, *args, **kwargs) -> dict:
        model = self.select_model()
        self._n_calls += 1
        response = model.query(*args, **kwargs)
        response["model_name"] = model.config.model_name
        return response

    def serialize(self) -> dict:
        return {
            "child_models": [model.serialize() for model in self.models],
            "info": {
                "config": {
                    "model": self.config.model_dump(mode="json"),
                    "model_type": f"{self.__class__.__module__}.{self.__class__.__name__}",
                },
            }
        }


class InterleavingModelConfig(BaseModel):
    model_kwargs: list[dict]
    sequence: list[int] | None = None
    """If set to 0, 0, 1, we will return the first model 2 times, then the second model 1 time,
    then the first model again, etc."""
    model_name: str = "interleaving"


class InterleavingModel(RouletteModel):
    def __init__(self, *, config_class: type = InterleavingModelConfig, **kwargs):
        """This "meta"-model alternates between the models in the sequence for every call"""
        super().__init__(config_class=config_class, **kwargs)

    def select_model(self) -> Model:
        if self.config.sequence is None:
            i_model = self._n_calls % len(self.models)
        else:
            i_model = self.config.sequence[self._n_calls % len(self.config.sequence)]
        return self.models[i_model]
