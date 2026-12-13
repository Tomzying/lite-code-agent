from contextlib import contextmanager
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import pytest
import yaml
from rich.console import Console

from litecode_agent.agents.interactive import InteractiveAgent
from litecode_agent.environments.local import LocalEnvironment
from litecode_agent.exceptions import TimeExceeded
from litecode_agent.models.test_models import (
    DeterministicModel,
    DeterministicResponseAPIToolcallModel,
    DeterministicToolcallModel,
    make_output,
    make_response_api_output,
    make_toolcall_output,
)
from litecode_agent.terminal import TerminalUI


@contextmanager
def mock_prompts(side_effect):
    """Patch both single-line and multiline prompt sessions with shared side_effect."""
    if callable(side_effect):
        se = side_effect
    else:
        it = iter(side_effect)

        def se(*args, **kwargs):
            return next(it)

    with patch("litecode_agent.agents.utils.prompt_user.prompt_session.prompt", side_effect=se):
        with patch("litecode_agent.agents.utils.prompt_user._multiline_prompt_session.prompt", side_effect=se):
            yield


# --- Helper functions to abstract message format differences ---


def get_text(msg: dict) -> str:
    """Extract text content from a message regardless of format."""
    content = msg.get("content")
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list) and content:
        return content[0].get("text", "")
    return ""


# --- Model factory functions ---


def make_text_model(outputs_spec: list[tuple[str, list[dict]]], **kwargs) -> DeterministicModel:
    """Create a DeterministicModel from a list of (content, actions) tuples."""
    return DeterministicModel(outputs=[make_output(content, actions) for content, actions in outputs_spec], **kwargs)


def make_tc_model(outputs_spec: list[tuple[str, list[dict]]], **kwargs) -> DeterministicToolcallModel:
    """Create a DeterministicToolcallModel from a list of (content, actions) tuples."""
    outputs = []
    for i, (content, actions) in enumerate(outputs_spec):
        tc_actions = []
        tool_calls = []
        for j, action in enumerate(actions):
            tool_call_id = f"call_{i}_{j}"
            tc_actions.append(
                {"tool_call_id": tool_call_id, "name": "bash", "arguments": {"command": action["command"]}}
            )
            tool_calls.append(
                {
                    "id": tool_call_id,
                    "type": "function",
                    "function": {"name": "bash", "arguments": f'{{"command": "{action["command"]}"}}'},
                }
            )
        outputs.append(make_toolcall_output(content, tool_calls, tc_actions))
    return DeterministicToolcallModel(outputs=outputs, **kwargs)


def make_response_api_model(
    outputs_spec: list[tuple[str, list[dict]]], **kwargs
) -> DeterministicResponseAPIToolcallModel:
    """Create a DeterministicResponseAPIToolcallModel from a list of (content, actions) tuples."""
    outputs = []
    for i, (content, actions) in enumerate(outputs_spec):
        api_actions = []
        for j, action in enumerate(actions):
            tool_call_id = f"call_resp_{i}_{j}"
            api_actions.append(
                {"tool_call_id": tool_call_id, "name": "bash", "arguments": {"command": action["command"]}}
            )
        outputs.append(make_response_api_output(content, api_actions))
    return DeterministicResponseAPIToolcallModel(outputs=outputs, **kwargs)


def _make_model(outputs: list[tuple[str, list[dict]]], **kwargs) -> DeterministicModel:
    """Create a DeterministicModel from a list of (content, actions) tuples.

    Kept for backward compatibility with tests that don't need parametrization.
    """
    return make_text_model(outputs, **kwargs)


# --- Fixtures ---


@pytest.fixture
def default_config():
    """Load default agent config from config/default.yaml"""
    config_path = Path("src/litecode_agent/config/default.yaml")
    with open(config_path) as f:
        config = yaml.safe_load(f)
    return config["agent"]


@pytest.fixture
def toolcall_config():
    """Load toolcall agent config from config/litecode.yaml"""
    config_path = Path("src/litecode_agent/config/litecode.yaml")
    with open(config_path) as f:
        config = yaml.safe_load(f)
    return config["agent"]


@pytest.fixture(params=["text", "toolcall", "response_api"])
def model_factory(request, default_config, toolcall_config):
    """Parametrized fixture that returns (factory_fn, config) for all three model types."""
    if request.param == "text":
        return make_text_model, default_config
    elif request.param == "toolcall":
        return make_tc_model, toolcall_config
    else:  # response_api
        return make_response_api_model, toolcall_config


def test_successful_completion_executes_tools_without_confirmation(model_factory):
    factory, config = model_factory
    with mock_prompts([""]):
        agent = InteractiveAgent(
            model=factory(
                [
                    ("Finishing", [{"command": "echo 'COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT'\necho 'completed'"}]),
                ]
            ),
            env=LocalEnvironment(),
            **config,
        )

        info = agent.run("Test completion")
        assert info["exit_status"] == "Submitted"
        assert info["submission"] == "completed\n"
        assert agent.n_calls == 1


def test_bang_command_runs_shell_without_entering_model_context(tmp_path):
    agent = InteractiveAgent(
        model=DeterministicModel(outputs=[]),
        env=LocalEnvironment(cwd=str(tmp_path)),
        system_template="system",
        instance_template="{{task}}",
        confirm_exit=False,
    )
    output = StringIO()
    agent.ui = TerminalUI("default", Console(file=output, color_system=None, width=100))
    with mock_prompts(["!printf shell-output", "next task"]):
        assert agent._prompt_and_handle_slash_commands("") == "next task"
    assert "shell-output" in output.getvalue()
    assert agent.model.current_index == -1 and agent.n_calls == 0
    assert agent.messages == []


def test_removed_mode_commands_are_unknown(model_factory):
    factory, config = model_factory
    agent = InteractiveAgent(model=factory([]), env=LocalEnvironment(), **config)
    output = StringIO()
    agent.ui = TerminalUI("default", Console(file=output, color_system=None, width=100))
    assert [agent.handle_command(command) for command in ("/auto", "/confirm", "/shell")] == ["", "", ""]
    assert output.getvalue().count("Unknown command") == 3


def _test_interruption_helper(
    factory, config, interruption_input, expected_message_fragment, problem_statement="Test interruption"
):
    """Helper function for testing interruption scenarios."""
    agent = InteractiveAgent(
        model=factory(
            [
                ("Initial step", [{"command": "echo 'will be interrupted'"}]),
                (
                    "Recovery",
                    [{"command": "echo 'COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT'\necho 'recovered from interrupt'"}],
                ),
            ]
        ),
        env=LocalEnvironment(),
        **config,
    )

    # Mock the query to raise KeyboardInterrupt on first call, then work normally
    original_query = agent.query
    call_count = 0

    def mock_query(*args, **kwargs):
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            raise KeyboardInterrupt()
        return original_query(*args, **kwargs)

    # Mock console.input based on the interruption_input parameter
    input_call_count = 0

    def mock_input(prompt, **kwargs):
        nonlocal input_call_count
        input_call_count += 1
        if input_call_count == 1:
            return interruption_input  # For the interruption handling
        return ""  # Confirm all subsequent actions

    with mock_prompts(mock_input):
        with patch.object(agent, "query", side_effect=mock_query):
            info = agent.run(problem_statement)

    assert info["exit_status"] == "Submitted"
    assert info["submission"] == "recovered from interrupt\n"
    # Check that the expected interruption message was added
    interrupt_messages = [msg for msg in agent.messages if expected_message_fragment in get_text(msg)]
    assert len(interrupt_messages) == 1

    return agent, interrupt_messages[0]


def test_interruption_handling_with_message(model_factory):
    """Test that interruption with user message is handled properly."""
    factory, config = model_factory
    agent, interrupt_message = _test_interruption_helper(factory, config, "User interrupted", "Interrupted by user")

    # Additional verification specific to this test
    assert "User interrupted" in get_text(interrupt_message)


def test_interruption_handling_empty_message(model_factory):
    """Test that interruption with empty input is handled properly."""
    factory, config = model_factory
    _test_interruption_helper(factory, config, "", "Temporary interruption caught")


# New comprehensive mode switching tests


def test_limits_exceeded_with_user_continuation(model_factory):
    """Test that when limits are exceeded, user can provide new limits and execution continues."""
    factory, config = model_factory
    # Create agent with very low limits that will be exceeded
    agent = InteractiveAgent(
        model=factory(
            [
                ("Step 1", [{"command": "echo 'first step'"}]),
                ("Step 2", [{"command": "echo 'second step'"}]),
                (
                    "Final step",
                    [
                        {
                            "command": "echo 'COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT'\necho 'completed after limit increase'"
                        }
                    ],
                ),
            ],
            cost_per_call=0.6,  # Will exceed cost_limit=0.5 on first call
        ),
        env=LocalEnvironment(),
        **{
            **config,
            "step_limit": 10,  # High enough to not interfere initially
            "cost_limit": 0.5,  # Will be exceeded with first model call (cost=0.6),
        },
    )

    # Mock input() to provide new limits when prompted (simulating an
    # interactive terminal, so isatty() must report True).
    with patch.object(InteractiveAgent, "_stdin_is_interactive", return_value=True):
        with mock_prompts(["10", "5.0", ""]):
            with patch("litecode_agent.agents.interactive.console.print"):
                info = agent.run("Test limits exceeded with continuation")

    assert info["exit_status"] == "Submitted"
    assert info["submission"] == "completed after limit increase\n"
    assert agent.n_calls == 3  # Should complete all 3 steps
    assert agent.config.step_limit == 10  # Should have updated step limit
    assert agent.config.cost_limit == 5.0  # Should have updated cost limit


def test_limits_exceeded_multiple_times_with_continuation(model_factory):
    """Test that limits can be exceeded and updated multiple times."""
    factory, config = model_factory
    agent = InteractiveAgent(
        model=factory(
            [
                ("Step 1", [{"command": "echo 'step1'"}]),
                ("Step 2", [{"command": "echo 'step2'"}]),
                ("Step 3", [{"command": "echo 'step3'"}]),
                ("Step 4", [{"command": "echo 'step4'"}]),
                (
                    "Final",
                    [
                        {
                            "command": "echo 'COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT'\necho 'completed after multiple increases'"
                        }
                    ],
                ),
            ],
            cost_per_call=1.0,  # Standard cost per call
        ),
        env=LocalEnvironment(),
        **{
            **config,
            "step_limit": 1,  # Will be exceeded after first step
            "cost_limit": 100.0,  # High enough to not interfere,
        },
    )

    # Mock input() to provide new limits multiple times (interactive terminal).
    # First limit increase: step_limit=2, then step_limit=10 when exceeded again
    with patch.object(InteractiveAgent, "_stdin_is_interactive", return_value=True):
        with mock_prompts(["2", "100.0", "10", "100.0", ""]):
            with patch("litecode_agent.agents.interactive.console.print"):
                info = agent.run("Test multiple limit increases")

    assert info["exit_status"] == "Submitted"
    assert info["submission"] == "completed after multiple increases\n"
    assert agent.n_calls == 5  # Should complete all 5 steps
    assert agent.config.step_limit == 10  # Should have final updated step limit


def test_limits_exceeded_non_interactive_stops_cleanly(model_factory):
    """Without a terminal (for example in CI), a breached limit must
    stop cleanly with a LimitsExceeded exit status instead of crashing on EOFError
    when trying to prompt for new limits."""
    factory, config = model_factory
    agent = InteractiveAgent(
        model=factory(
            [("Step 1", [{"command": "echo 'first step'"}])],
            cost_per_call=0.6,  # exceeds cost_limit after the first call
        ),
        env=LocalEnvironment(),
        **{
            **config,
            "step_limit": 10,
            "cost_limit": 0.5,
        },
    )

    with patch.object(InteractiveAgent, "_stdin_is_interactive", return_value=False):
        with patch("builtins.input", side_effect=AssertionError("input() must not be called")) as mock_in:
            with patch("litecode_agent.agents.interactive.console.print"):
                info = agent.run("Test non-interactive limit stop")

    assert info["exit_status"] == "LimitsExceeded"
    assert agent.n_calls == 1  # one model call happened, the next was blocked by the limit
    mock_in.assert_not_called()


def test_time_exceeded_never_prompts(model_factory):
    """A wall-clock limit can't be lifted by raising step/cost limits, so it must
    always stop cleanly -- even with an interactive terminal -- rather than prompt
    (which would otherwise loop forever)."""
    factory, config = model_factory
    agent = InteractiveAgent(
        model=factory([("Step 1", [{"command": "echo 'first step'"}])]),
        env=LocalEnvironment(),
        **{**config, "step_limit": 10, "cost_limit": 100.0, "wall_time_limit_seconds": 1},
    )
    agent._start_time = 0  # force the wall-clock budget to be already exhausted

    with patch.object(InteractiveAgent, "_stdin_is_interactive", return_value=True):
        with patch("builtins.input", side_effect=AssertionError("input() must not be called")) as mock_in:
            with patch("litecode_agent.agents.interactive.console.print"):
                with pytest.raises(TimeExceeded):
                    agent.query()

    assert agent.n_calls == 0  # limit tripped before any model call
    mock_in.assert_not_called()


def test_continue_after_completion_with_new_task(model_factory):
    """Test that user can provide a new task when agent wants to finish."""
    factory, config = model_factory
    with mock_prompts(
        [
            "Create a new file",  # Provide new task when agent wants to finish
            "",  # Don't provide another task after second completion (finish)
        ]
    ):
        agent = InteractiveAgent(
            model=factory(
                [
                    (
                        "First task",
                        [{"command": "echo 'COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT'\necho 'first task completed'"}],
                    ),
                    (
                        "Second task",
                        [{"command": "echo 'COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT'\necho 'new task completed'"}],
                    ),
                ]
            ),
            env=LocalEnvironment(),
            **config,
        )

        info = agent.run("Complete the initial task")
        assert info["exit_status"] == "Submitted"
        assert info["submission"] == "new task completed\n"
        assert agent.n_calls == 2
        # Should have the new task message in conversation
        new_task_messages = [
            msg for msg in agent.messages if "The user added a new task: Create a new file" in get_text(msg)
        ]
        assert len(new_task_messages) == 1


def test_continue_after_completion_without_new_task(model_factory):
    """Test that agent finishes normally when user doesn't provide a new task."""
    factory, config = model_factory
    with mock_prompts(
        [
            "",  # Don't provide new task when agent wants to finish (empty input)
        ]
    ):
        agent = InteractiveAgent(
            model=factory(
                [
                    (
                        "Task completion",
                        [{"command": "echo 'COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT'\necho 'original task completed'"}],
                    ),
                ]
            ),
            env=LocalEnvironment(),
            **config,
        )

        info = agent.run("Complete the task")
        assert info["exit_status"] == "Submitted"
        assert info["submission"] == "original task completed\n"
        assert agent.n_calls == 1
        # Should not have any new task messages
        new_task_messages = [msg for msg in agent.messages if "The user added a new task" in get_text(msg)]
        assert len(new_task_messages) == 0


def test_continue_after_completion_multiple_cycles(model_factory):
    """Test multiple continuation cycles with new tasks."""
    factory, config = model_factory
    with mock_prompts(
        [
            "Second task",  # Provide first new task
            "Third task",  # Provide second new task
            "",  # Don't provide another task (finish)
        ]
    ):
        agent = InteractiveAgent(
            model=factory(
                [
                    ("First", [{"command": "echo 'COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT'\necho 'first completed'"}]),
                    ("Second", [{"command": "echo 'COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT'\necho 'second completed'"}]),
                    ("Third", [{"command": "echo 'COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT'\necho 'third completed'"}]),
                ]
            ),
            env=LocalEnvironment(),
            **config,
        )

        info = agent.run("Initial task")
        assert info["exit_status"] == "Submitted"
        assert info["submission"] == "third completed\n"
        assert agent.n_calls == 3
        # Should have both new task messages
        new_task_messages = [msg for msg in agent.messages if "The user added a new task" in get_text(msg)]
        assert len(new_task_messages) == 2
        assert "Second task" in get_text(new_task_messages[0])
        assert "Third task" in get_text(new_task_messages[1])


def test_confirm_exit_enabled_asks_for_confirmation(model_factory):
    """Test that when confirm_exit=True, agent asks for confirmation before finishing."""
    factory, config = model_factory
    with mock_prompts([""]):
        agent = InteractiveAgent(
            model=factory(
                [
                    ("Finishing", [{"command": "echo 'COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT'\necho 'completed'"}]),
                ]
            ),
            env=LocalEnvironment(),
            **{
                **config,
                "confirm_exit": True,  # Should ask for confirmation
            },
        )

        info = agent.run("Test confirm exit enabled")
        assert info["exit_status"] == "Submitted"
        assert info["submission"] == "completed\n"
        assert agent.n_calls == 1


def test_submission_is_rendered_before_exit_confirmation(toolcall_config):
    summary = "FINAL-SUMMARY-BEFORE-CONFIRMATION"
    model = DeterministicToolcallModel(outputs=[make_toolcall_output(summary, [], [])])
    agent = InteractiveAgent(
        model=model,
        env=LocalEnvironment(),
        **{**toolcall_config, "confirm_exit": True},
    )
    output = StringIO()
    agent.ui = TerminalUI("default", Console(file=output, color_system=None, width=100))
    text_before_prompt = []

    def finish_after_inspecting_summary(*args, **kwargs):
        text_before_prompt.append(output.getvalue())
        return ""

    with mock_prompts(finish_after_inspecting_summary):
        assert agent.run("Finish with a final answer")["submission"] == summary

    rendered = output.getvalue()
    assert summary in text_before_prompt[0]
    assert rendered.index(summary) < rendered.index("empty Enter exit")
    assert rendered == text_before_prompt[0]


def test_confirm_exit_disabled_exits_immediately(model_factory):
    """Test that when confirm_exit=False, agent exits immediately without asking."""
    factory, config = model_factory
    with mock_prompts([]):
        agent = InteractiveAgent(
            model=factory(
                [
                    ("Finishing", [{"command": "echo 'COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT'\necho 'completed'"}]),
                ]
            ),
            env=LocalEnvironment(),
            **{
                **config,
                "confirm_exit": False,  # Should NOT ask for confirmation
            },
        )

        info = agent.run("Test confirm exit disabled")
        assert info["exit_status"] == "Submitted"
        assert info["submission"] == "completed\n"
        assert agent.n_calls == 1


def test_submitted_tool_call_is_recorded_as_executed(toolcall_config):
    agent = InteractiveAgent(
        model=make_tc_model([("Finish", [{"command": "echo 'COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT'\necho 'done'"}])]),
        env=LocalEnvironment(),
        **{**toolcall_config, "confirm_exit": False},
    )

    assert agent.run("Finish")["exit_status"] == "Submitted"
    assert agent.messages[-2]["extra"]["returncode"] == 0
    assert agent.messages[-2]["extra"]["exception_info"] == ""


def test_confirm_exit_with_new_task_continues_execution(model_factory):
    """Test that when user provides new task at exit confirmation, agent continues."""
    factory, config = model_factory
    with mock_prompts(
        [
            "Please do one more thing",  # Provide new task instead of exiting
            "",  # No new task on second exit confirmation
        ]
    ):
        agent = InteractiveAgent(
            model=factory(
                [
                    ("First task", [{"command": "echo 'COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT'\necho 'first done'"}]),
                    (
                        "Additional task",
                        [{"command": "echo 'COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT'\necho 'additional done'"}],
                    ),
                ]
            ),
            env=LocalEnvironment(),
            **{
                **config,
                "confirm_exit": True,
            },
        )

        info = agent.run("Test exit with new task")
        assert info["exit_status"] == "Submitted"
        assert info["submission"] == "additional done\n"
        assert agent.n_calls == 2
        # Check that the new task was added to the conversation
        new_task_messages = [msg for msg in agent.messages if "Please do one more thing" in get_text(msg)]
        assert len(new_task_messages) == 1


def test_confirm_exit_config_field_defaults(model_factory):
    """Test that confirm_exit field has correct default value."""
    factory, config = model_factory
    agent = InteractiveAgent(
        model=factory([]),
        env=LocalEnvironment(),
        **config,
    )
    # Default should be True
    assert agent.config.confirm_exit is True


def test_confirm_exit_config_field_can_be_set(model_factory):
    """Test that confirm_exit field can be explicitly set."""
    factory, config = model_factory
    agent_with_confirm = InteractiveAgent(
        model=factory([]),
        env=LocalEnvironment(),
        **{
            **config,
            "confirm_exit": True,
        },
    )
    assert agent_with_confirm.config.confirm_exit is True

    agent_without_confirm = InteractiveAgent(
        model=factory([]),
        env=LocalEnvironment(),
        **{
            **config,
            "confirm_exit": False,
        },
    )
    assert agent_without_confirm.config.confirm_exit is False


def test_submission_enter_quits(model_factory):
    """Test: agent submits → Enter → quit for real."""
    factory, config = model_factory
    with mock_prompts([""]):  # At submission prompt: Enter to quit
        agent = InteractiveAgent(
            model=factory(
                [("Finishing", [{"command": "echo 'COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT'\necho 'completed'"}])],
            ),
            env=LocalEnvironment(),
            **config,
        )
        info = agent.run("Solve the issue")
    assert info["exit_status"] == "Submitted"
    assert info["submission"] == "completed\n"
    assert agent.n_calls == 1
