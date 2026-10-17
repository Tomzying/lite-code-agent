import logging
from collections.abc import Callable

import litellm

from litecode_agent.models.litellm_model import LitellmModel, LitellmModelConfig
from litecode_agent.models.responses import ResponsesFormat
from litecode_agent.models.utils.actions_toolcall_response import (
    response_tool_specs,
)
from litecode_agent.tools import Tools

logger = logging.getLogger("litecode_agent.models.litellm_response")


class LitellmResponseModelConfig(LitellmModelConfig):
    pass


class LitellmResponseModel(ResponsesFormat, LitellmModel):
    budget_style = "responses"

    def __init__(self, *, config_class: Callable = LitellmResponseModelConfig, **kwargs):
        super().__init__(config_class=config_class, **kwargs)

    def _query(self, messages: list[dict[str, str]], *, tools: Tools | None = None, **kwargs):
        try:
            return litellm.responses(
                model=self.config.model_name,
                input=messages,
                tools=response_tool_specs(tools),
                **(self.request_options(kwargs) | self.credential_options() | {"num_retries": 0}),
            )
        except litellm.exceptions.AuthenticationError as e:
            e.message += " You can permanently set your API key with `litecode-extra config set KEY VALUE`."
            raise e

