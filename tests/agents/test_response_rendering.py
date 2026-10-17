from io import StringIO

from rich.console import Console

from litecode_agent.agents.default import DefaultAgent
from litecode_agent.agents.interactive import InteractiveAgent
from litecode_agent.environments.local import LocalEnvironment
from litecode_agent.models.test_models import (
    DeterministicModel,
    DeterministicResponseAPIToolcallModel,
    make_output,
    make_response_api_output,
)
from litecode_agent.terminal import TerminalUI


def test_response_answer_is_rendered_once_live_and_after_resume(tmp_path):
    answer = "This is the answer."
    agent = InteractiveAgent(
        DeterministicResponseAPIToolcallModel(outputs=[make_response_api_output(answer, [])]),
        LocalEnvironment(cwd=str(tmp_path)),
        system_template="system",
        instance_template="{{task}}",
        confirm_exit=False,
        mode="auto",
        output_path=tmp_path / "run.json",
    )
    live = StringIO()
    agent.ui = TerminalUI("plain", Console(file=live, width=120, no_color=True))
    assert agent.run("question")["exit_status"] == "Answered"
    assert live.getvalue().count(answer) == 1 and "Feedback" not in live.getvalue()
    restored = StringIO()
    agent.ui = TerminalUI("plain", Console(file=restored, width=120, no_color=True))
    agent.replay_history(agent.messages)
    assert restored.getvalue().count(answer) == 1 and "Feedback" not in restored.getvalue()
    agent.add_messages({"type": "internal_envelope", "content": "internal-wrapper"})
    assert "internal-wrapper" not in restored.getvalue()


def test_text_tool_invocation_retries_without_execution_and_stops_when_repeated(tmp_path):
    fake = (
        "I'll inspect it.\n<function=bash>\n<parameter=command>touch forbidden</parameter>\n</function>\n</tool_call>"
    )
    agent = DefaultAgent(
        DeterministicModel(outputs=[make_output(fake, [], 0.1), make_output("No edit needed.", [], 0.1)]),
        LocalEnvironment(cwd=str(tmp_path)),
        system_template="system",
        instance_template="{{task}}",
    )
    assert agent.run("task")["verification_status"] == "unverified"
    assert agent.n_calls == 2 and abs(agent.cost - 0.2) < 1e-9 and not (tmp_path / "forbidden").exists()
    repeated = DefaultAgent(
        DeterministicModel(outputs=[make_output(fake, [], 0.1)] * 3),
        LocalEnvironment(cwd=str(tmp_path)),
        system_template="system",
        instance_template="{{task}}",
        max_consecutive_format_errors=2,
    )
    assert repeated.run("task")["exit_status"] == "RepeatedFormatError" and repeated.n_calls == 2
