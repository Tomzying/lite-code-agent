import pytest

from litecode_agent.run.benchmarks.explicit_edit import request_blocked


@pytest.mark.parametrize(("status", "complete", "edits", "timed_out", "blocked"), [
    ("PermissionDeniedError", False, 0, False, True),
    ("AuthenticationError", False, 0, False, True),
    ("RateLimitError", False, 0, False, True),
    ("TimeExceeded", False, 0, False, True),
    ("TimeExceeded", True, 1, False, False),
    ("Answered", True, 0, False, False),
    ("RepeatedFormatError", True, 1, False, False),
    ("LimitsExceeded", True, 1, False, False),
])
def test_request_failures_stop_queue_without_confusing_editing_failures(status, complete, edits, timed_out, blocked):
    assert request_blocked({
        "execution": {"metrics": {"exit_status": status, "usage_complete": complete}, "timed_out": timed_out},
        "edit_calls": edits,
    }) is blocked
