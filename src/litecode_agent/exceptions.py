class InterruptAgentFlow(Exception):
    """Raised to interrupt the agent flow and add messages."""

    def __init__(self, *messages: dict):
        self.messages = messages
        super().__init__()


class Submitted(InterruptAgentFlow):
    """Raised when the agent has completed its task."""


class LimitsExceeded(InterruptAgentFlow):
    """Raised when the agent has exceeded its cost or step limit."""


class TimeExceeded(LimitsExceeded):
    """Raised when the agent has exceeded its wall-clock time limit."""


class ContextBudgetExceeded(InterruptAgentFlow):
    """A projected request cannot safely fit its configured context budget."""


class ExecutionBlocked(InterruptAgentFlow):
    """Repeated diagnosed execution failures require a changed environment or strategy."""


class UserInterruption(InterruptAgentFlow):
    """Raised when the user interrupts the agent."""


class OutputTruncated(InterruptAgentFlow):
    """The provider stopped generation before completing the response."""


class FormatError(InterruptAgentFlow):
    """Raised when the LM's output is not in the expected format."""
