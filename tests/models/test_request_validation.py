import time
from threading import Event

import litellm
import pytest

from litecode_agent.agents.interactive import InteractiveAgent
from litecode_agent.environments.local import LocalEnvironment
from litecode_agent.exceptions import UserInterruption
from litecode_agent.models.litellm_model import LitellmModel
from litecode_agent.terminal.commands import MODES, USER_ICON
from litecode_agent.terminal.ui import message_parts


def test_unknown_deepseek_model_is_rejected_before_switch_or_request():
    current = LitellmModel(model_name="deepseek/deepseek-v4-pro")
    agent = InteractiveAgent(current, LocalEnvironment(), system_template="system", instance_template="{{task}}")
    assert agent.handle_command("/model deepseek/deepseek-v4-flush") == ""
    assert agent.model is current and agent.model_changes == []
    with pytest.raises(ValueError, match="deepseek-v4-flash"):
        LitellmModel(model_name="deepseek/deepseek-v4-flush").query([{"role": "user", "content": "hi"}])
    LitellmModel(model_name="deepseek/deepseek-v4-flash").validate_model_name()
    LitellmModel(model_name="deepseek/deepseek-flash").validate_model_name()
    assert agent.handle_command("/model deepseek/deepseek-v4-flash") == "/model"
    assert agent.model.config.model_name == "deepseek/deepseek-v4-flash"
    assert MODES["auto"][0] == USER_ICON == "❯"
    assert message_parts("user", "hi", 80, markdown=False)[0].plain.startswith("❯ User:")
    assert message_parts("agent", "hi", 80, markdown=False)[0].plain.startswith("◆ Agent:")


class RejectingModel(LitellmModel):
    def __init__(self, error, pause=None):
        super().__init__(model_name="offline-test")
        self.error = error
        self.calls = 0
        self.pause = pause

    def _query(self, messages, **kwargs):
        self.calls += 1
        if self.pause:
            self.pause.set()
        raise self.error


def test_bad_requests_abort_without_retries():
    model = RejectingModel(
        litellm.exceptions.BadRequestError(message="Unknown model", model="offline-test", llm_provider="openai")
    )
    start = time.monotonic()
    with pytest.raises(litellm.exceptions.BadRequestError):
        model.query([{"role": "user", "content": "hi"}])
    assert model.calls == 1 and time.monotonic() - start < 1


def test_pause_interrupts_retry_backoff_without_another_request():
    pause = Event()
    model = RejectingModel(
        litellm.exceptions.APIError(
            status_code=503, message="unavailable", model="offline-test", llm_provider="openai"
        ),
        pause,
    )
    agent = InteractiveAgent(model, LocalEnvironment(), system_template="system", instance_template="{{task}}")
    agent.pause_requested = pause
    start = time.monotonic()
    with pytest.raises(UserInterruption) as error:
        agent.query()
    assert model.calls == 1 and time.monotonic() - start < 1
    assert error.value.messages[0]["extra"]["interrupt_type"] == "UserPause"


def test_current_flash_api_name_retains_cost_accounting():
    response = litellm.ModelResponse(
        model="deepseek-flash",
        choices=[{"finish_reason": "stop", "message": {"role": "assistant", "content": "done"}}],
        usage={"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110},
    )
    current = LitellmModel(model_name="deepseek/deepseek-flash")._calculate_cost(response)
    legacy = LitellmModel(model_name="deepseek/deepseek-v4-flash")._calculate_cost(response)
    assert current == legacy and current["cost"] > 0
