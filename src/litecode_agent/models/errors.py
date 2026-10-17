"""Provider error compatibility belongs at the model boundary."""

from litellm.exceptions import ContextWindowExceededError


class ProviderContextError(Exception):
    pass


CONTEXT_ERRORS = (ProviderContextError, ContextWindowExceededError)
