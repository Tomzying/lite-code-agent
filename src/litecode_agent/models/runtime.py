"""Request execution shared by SDK adapters, independent of provider response formats."""

import logging
import sys
import time
from collections.abc import Callable
from copy import deepcopy

from litecode_agent.exceptions import FormatError, InterruptAgentFlow, OutputTruncated, TimeExceeded
from litecode_agent.models import GLOBAL_MODEL_STATS
from litecode_agent.models.errors import ProviderContextError
from litecode_agent.models.utils.budget import RequestBudgetMixin
from litecode_agent.models.utils.retry import retry
from litecode_agent.utils.serialize import public_config

logger = logging.getLogger(__name__)


def query_with_retries(model, messages: list[dict], logger: logging.Logger, **kwargs) -> tuple[object, dict]:
    """Run a provider query with one global reservation for all attempts."""
    with GLOBAL_MODEL_STATS.reserve_call():
        for attempt in retry(logger=logger, abort_exceptions=model.abort_exceptions):
            with attempt:
                response = model._query(model._prepare_messages_for_api(messages), **kwargs)
    model.remember_response_model(response)
    cost = model._calculate_cost(response)
    GLOBAL_MODEL_STATS.add_cost(cost["cost"])
    return response, cost


def serialized_response(response) -> dict | str:
    try:
        return response.model_dump(mode="json") if hasattr(response, "model_dump") else dict(response)
    except Exception:
        return repr(response)


def normalized_usage(response: dict | str) -> dict:
    usage = (response.get("usage") or {}) if isinstance(response, dict) else {}
    output = usage.get("completion_tokens_details") or usage.get("output_tokens_details") or {}
    inputs = usage.get("prompt_tokens_details") or usage.get("input_tokens_details") or {}
    return {
        "input_tokens": usage.get("prompt_tokens", usage.get("input_tokens")),
        "output_tokens": usage.get("completion_tokens", usage.get("output_tokens")),
        "reasoning_tokens": output.get("reasoning_tokens"),
        "cache_read_tokens": usage.get("prompt_cache_hit_tokens", inputs.get("cached_tokens")),
        "cache_write_tokens": usage.get("cache_creation_input_tokens"),
    }


class ModelRuntime(RequestBudgetMixin):
    portable_history = True
    cost_known = True

    def __init__(self) -> None:
        self.interrupt_check: Callable[[], None] | None = None
        self.request_events: list[dict] = []
        self.query_number = 0
        self.response_model: str | None = None

    def restore_runtime(self, state: dict) -> None:
        events = state.get("model_requests", [])
        if not isinstance(events, list) or any(not isinstance(event, dict) or not isinstance(event.get("query"), int) for event in events):
            raise ValueError("Invalid model request history")
        self.request_events = deepcopy(events)
        self.query_number = max((event["query"] for event in self.request_events), default=0)
        self.restore_capabilities(state)

    def validate_history(self, messages: list[dict]) -> None:
        self._prepare_messages_for_api(deepcopy(messages))

    def set_interrupt_check(self, check: Callable[[], None] | None) -> None:
        self.interrupt_check = check

    def _tracked_query(self, messages: list[dict], *, attempt_number: int, **kwargs):
        event = {
            "schema_version": 1,
            "query": self.query_number,
            "attempt": attempt_number,
            "purpose": self._request_purpose,
            "model": self.config.model_name,
            "auth_type": getattr(getattr(self.config, "auth", None), "type", "api_key"),
            "api_style": self.budget_style,
            "started_at": time.time(),
            "status": "pending",
        }
        self.request_events.append(event)
        started = time.monotonic()
        try:
            response = self._query(messages, **kwargs)
            raw = serialized_response(response)
            event.update(status="completed", usage=normalized_usage(raw), validation="pending")
            if isinstance(raw, dict) and isinstance(raw.get("model"), str) and raw["model"]:
                self.response_model = raw["model"]
                event["response_model"] = self.response_model
            return response
        finally:
            event["seconds"] = time.monotonic() - started
            if error := sys.exc_info()[1]:
                event.update(status="failed", error_type=type(error).__name__)
                if isinstance(usage := getattr(error, "usage", None), dict):
                    event["usage"] = normalized_usage({"usage": usage})
                if isinstance(code := getattr(error, "status_code", None), int):
                    event["http_status"] = code
                if self.context_window_error(error):
                    raise ProviderContextError("Provider context window exceeded") from error

    def context_window_error(self, error: Exception) -> bool:
        return False

    def deadline_options(self, seconds: float) -> dict:
        return {"request_deadline": time.monotonic() + seconds}

    def validate_model_name(self) -> None:
        pass

    def query(self, messages: list[dict], **kwargs) -> dict:
        self.query_number += 1
        self.validate_model_name()
        deadline = kwargs.pop("request_deadline", None)
        purpose = kwargs.pop("request_purpose", None)
        self._request_purpose = purpose or ("summary" if getattr(self, "_summary_mode", False) else "task")

        def check_request() -> None:
            if self.interrupt_check:
                self.interrupt_check()
            if deadline is not None and time.monotonic() >= deadline:
                raise TimeExceeded({"role": "exit", "content": "Request time budget exhausted",
                                    "extra": {"exit_status": "TimeExceeded", "submission": ""}})

        with GLOBAL_MODEL_STATS.reserve_call():
            for attempt in retry(
                logger=logger,
                abort_exceptions=[*self.abort_exceptions, InterruptAgentFlow],
                interrupt_check=check_request,
            ):
                with attempt:
                    check_request()
                    options = dict(kwargs)
                    if deadline is not None:
                        configured = kwargs.get("timeout", self.config.model_kwargs.get("timeout", 60))
                        options["timeout"] = min(
                            configured if isinstance(configured, (int, float)) else 60,
                            max(0.001, deadline - time.monotonic()),
                        )
                    response = self._tracked_query(
                        self._prepare_messages_for_api(messages),
                        attempt_number=attempt.retry_state.attempt_number,
                        **options,
                    )
        raw = serialized_response(response)
        cost_output = self._calculate_cost(response)
        self.request_events[-1].update(cost_usd=cost_output.get("cost") if cost_output.get("cost_known", self.cost_known) else None,
                                       cost_source=cost_output.get("cost_source", "api_price_estimate"))
        GLOBAL_MODEL_STATS.add_cost(cost_output["cost"])
        try:
            actions = self._parse_actions(response)
        except (FormatError, OutputTruncated) as error:
            self.request_events[-1]["validation"] = "rejected"
            error.messages[0]["extra"].update(cost_output, response=raw)
            raise
        self.request_events[-1]["validation"] = "accepted"
        message = self._response_message(response)
        message.setdefault("extra", {}).update(actions=actions, **cost_output, timestamp=time.time())
        return message

    def get_template_vars(self, **kwargs) -> dict:
        return self.config.model_dump()

    def serialize(self) -> dict:
        return {"model_requests": self.request_events, "response_model": self.response_model,
                "info": {"config": {"model": public_config(self.config.model_dump(mode="json")),
                                    "model_type": f"{type(self).__module__}.{type(self).__name__}"}}}
