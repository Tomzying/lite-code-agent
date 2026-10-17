"""Retry utility for model queries."""

import logging
import os
import time
from collections.abc import Callable

from tenacity import (
    Retrying,
    before_sleep_log,
    retry_if_not_exception_type,
    stop_after_attempt,
    wait_exponential,
)


def retry(
    *,
    logger: logging.Logger,
    abort_exceptions: list[type[Exception]],
    interrupt_check: Callable[[], None] | None = None,
) -> Retrying:
    """Thin wrapper around tenacity.Retrying to make use of global config etc.

    Args:
        logger: Logger to use for reporting retries
        abort_exceptions: Exceptions to abort on.

    Returns:
        A tenacity.Retrying object.
    """

    def sleep(seconds: float) -> None:
        if interrupt_check is None:
            time.sleep(seconds)
            return
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            interrupt_check()
            time.sleep(min(0.1, max(0, deadline - time.monotonic())))
        interrupt_check()

    return Retrying(
        reraise=True,
        sleep=sleep,
        stop=stop_after_attempt(int(os.getenv("LITECODE_MODEL_RETRY_STOP_AFTER_ATTEMPT", "3"))),
        wait=wait_exponential(multiplier=1, min=4, max=60),
        before_sleep=before_sleep_log(logger, logging.WARNING),
        retry=retry_if_not_exception_type(tuple(abort_exceptions)),
    )
