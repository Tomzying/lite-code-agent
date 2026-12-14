from io import StringIO

import pytest
from rich.console import Console

from litecode_agent.models.litellm_model import LitellmModel
from litecode_agent.models.openai_response_model import OpenAIResponseModel
from litecode_agent.terminal import TerminalUI
from litecode_agent.terminal.theme import NOTICE_COLOR
from litecode_agent.terminal.ui import format_duration, model_label, notice_block


def make_ui(mode="default", *, markdown=True) -> tuple[TerminalUI, StringIO]:
    output = StringIO()
    return TerminalUI(mode, Console(file=output, color_system=None, width=100), markdown=markdown), output


@pytest.mark.parametrize(("seconds", "expected"), [
    (-1, "0.0s"), (14.7, "14.7s"), (59.96, "1m 0s"), (125, "2m 5s"),
    (3599.96, "1h 0m 0s"), (3700, "1h 1m 40s"),
])
def test_elapsed_units_and_rounding(seconds, expected):
    ui, output = make_ui()
    ui.final({"task_status": "completed"}, "done", elapsed=seconds)
    assert format_duration(seconds) == expected and expected in output.getvalue()


def test_restored_session_prompt_is_one_separated_notice():
    ui, output = make_ui()
    ui.message("assistant", "Previous answer")
    ui.resumed("session.json", messages=18, steps=8, cost=0.02, waiting_for_task=True)
    lines = output.getvalue().splitlines()
    title = next(i for i, line in enumerate(lines) if "Session restored" in line)
    assert not lines[title - 1].strip()
    assert lines[title].startswith("  Session restored")
    assert "18 messages" in lines[title + 1] and "$0.02" in lines[title + 1]
    assert lines[title + 2].strip() == "session.json"
    assert lines[title + 3].strip() == "Enter a new task to continue · empty Enter exits"
    assert not lines[title + 4].strip()


def test_operational_notices_share_color_and_spacing():
    block = notice_block("Unknown command", "Type / to see available commands.\n\n\nTry again.")
    assert block.renderable.style == f"bold {NOTICE_COLOR}"
    assert all(span.style == NOTICE_COLOR for span in block.renderable.spans)
    assert "\n\n\n" not in block.renderable.plain
    ui, output = make_ui()
    ui.notice("Unknown command", "Type / to see available commands.")
    assert [line.rstrip() for line in output.getvalue().splitlines()] == [
        "", "  Unknown command", "  Type / to see available commands.", "",
    ]


@pytest.mark.parametrize(("model", "expected"), [
    (OpenAIResponseModel(model_name="gpt-6-sol"), "openai/gpt-6-sol"),
    (OpenAIResponseModel(model_name="openai/gpt-6-sol"), "openai/gpt-6-sol"),
    (LitellmModel(model_name="deepseek/deepseek-v4-pro"), "deepseek/deepseek-v4-pro"),
    (LitellmModel(model_name="dashscope/qwen3"), "dashscope/qwen3"),
    (LitellmModel(model_name="gpt-4"), "openai/gpt-4"),
    (LitellmModel(model_name="custom-alias"), "unknown/custom-alias"),
])
def test_model_labels_use_provider_metadata_without_inventing_a_vendor(model, expected):
    assert model_label(model) == expected


def test_exit_summary_reports_saved_location_and_cost_scope(tmp_path):
    ui, output = make_ui()
    path = tmp_path / "session.json"
    path.write_text("{}")
    ui.exit_summary(name="Fix login", model="provider/model", elapsed=12.3, cost=0.025, calls=8, path=path)
    text = output.getvalue()
    assert "Fix login" in text and "provider/model" in text
    assert "12.3s (this run)" in text and "$0.0250" in text and "8 (session total)" in text
    assert "session.json" in text and "Not saved" not in text
    output.seek(0)
    output.truncate()
    ui.exit_summary(name="Untitled", model="offline", elapsed=1, cost=0, calls=0, path=tmp_path / "missing.json")
    assert "Not saved" in output.getvalue() and "missing.json" not in output.getvalue()


def test_markdown_can_be_rendered_or_left_plain():
    rendered, rendered_output = make_ui()
    plain, plain_output = make_ui(markdown=False)

    rendered.assistant("**done**", step=2, cost=0.25)
    plain.assistant("**done**", step=2, cost=0.25)

    assert "Agent: done" in rendered_output.getvalue()
    assert "**done**" not in rendered_output.getvalue()
    assert "**done**" in plain_output.getvalue()


def test_tool_results_have_status_metadata_and_failure_output():
    ui, output = make_ui()

    ui.tool_result(
        {"tool_name": "search_code", "returncode": 0, "matches": 3, "duration": 0.12, "raw_output": "a.py:4"}
    )
    ui.tool_result({"tool_name": "run_test", "returncode": 1, "failed": 1, "raw_output": "assertion failed"})

    text = output.getvalue()
    assert "✓ search_code · 0.12s · 3 matches" in text
    assert "✗ run_test · 1 failed" in text
    assert "assertion failed" in text


def test_quiet_mode_hides_success_but_keeps_failures_and_final_result():
    ui, output = make_ui("quiet")

    ui.tool_result({"tool_name": "read_file", "returncode": 0, "raw_output": "source"})
    ui.tool_result({"tool_name": "bash", "returncode": 2, "raw_output": "bad command"})
    ui.tool_result({
        "tool_name": "explore_codebase",
        "returncode": 0,
        "children": [{"status": "Answered"}, {"status": "TimeExceeded"}],
    })
    ui.final(
        {},
        "fallback",
    )

    text = output.getvalue()
    assert "read_file" not in text
    assert "✗ bash" in text and "bad command" in text
    assert "⚠ explore_codebase · 1/2 answered" in text and "Investigator 2 · TimeExceeded" in text
    assert "fallback" in text


def test_final_respects_markdown_setting_and_plain_mode():
    rendered, rendered_output = make_ui()
    disabled, disabled_output = make_ui(markdown=False)
    plain, plain_output = make_ui("plain")
    content = "## Project\n\n**agent-demo** uses `pytest`.\n\n- Run tests"
    rendered.final({"submission": content, "task_status": "completed"}, "fallback")
    disabled.final({"submission_details": {"summary": content, "status": "completed"}}, "fallback")
    plain.final({}, content)
    assert "**agent-demo**" not in rendered_output.getvalue()
    assert "agent-demo" in rendered_output.getvalue() and "Run tests" in rendered_output.getvalue()
    assert "**agent-demo**" in disabled_output.getvalue() and "## Project" in plain_output.getvalue()


def test_role_boundaries_spacing_and_final_answer_are_explicit():
    ui, output = make_ui(markdown=False)
    ui.task("[literal] request")
    ui.assistant("Investigating", step=1, cost=0)
    ui.tool_call("bash", "echo [literal]")
    ui.tool_result({"tool_name": "bash", "returncode": 0, "raw_output": "evidence"})
    ui.final({"task_status": "completed", "submission": "Conclusion"}, "")
    text = output.getvalue()
    assert "User: [literal] request" in text
    assert "\n\n◆ Agent:" in text and "\n\n  ⚙ tool" in text
    assert "echo [literal]" in text
    assert "Final answer" not in text
    assert "◆ Agent: Conclusion\n\ncompleted" in "\n".join(line.rstrip() for line in text.splitlines())
    assert text.index("evidence") < text.rindex("◆ Agent:") < text.index("Conclusion") < text.index("completed")


def test_successful_tool_output_is_compact_but_verbose_and_failures_keep_evidence():
    default, default_output = make_ui()
    verbose, verbose_output = make_ui("verbose")
    failed, failed_output = make_ui()
    result = {"tool_name": "bash", "returncode": 0, "raw_output": "\n".join(f"line {i}" for i in range(20))}
    default.tool_result(result)
    verbose.tool_result(result)
    failed.tool_result(result | {"returncode": 1})
    assert "14 more lines" in default_output.getvalue() and "line 19" not in default_output.getvalue()
    assert "line 19" in verbose_output.getvalue() and "line 19" in failed_output.getvalue()


def test_shared_markdown_theme_renders_headings_and_code_without_default_colors():
    from litecode_agent.terminal.theme import BACKGROUND, MUTED_COLOR, TEXT_COLOR, THEME, LitecodeMarkdown

    themed = Console(width=80, theme=THEME)
    segments = list(
        themed.render(LitecodeMarkdown(
            "## Heading\n\n**Bold** *Italic* ***Nested*** `value` [Link](https://example.com)\n\n"
            "| Header |\n| --- |\n| Cell |\n\n```python\ndef hello():\n    return 'world'\n```"
        ))
    )
    heading = next(segment for segment in segments if "Heading" in segment.text)
    assert heading.style.color.get_truecolor().hex.lower() == TEXT_COLOR.lower()
    assert all(
        segment.style.color.get_truecolor().hex.lower() in {TEXT_COLOR.lower(), MUTED_COLOR.lower()}
        for segment in segments if segment.text.strip() and segment.style and segment.style.color
    )
    backgrounds = {
        segment.style.bgcolor.get_truecolor().hex.lower()
        for segment in segments
        if segment.style and segment.style.bgcolor
    }
    assert backgrounds == {BACKGROUND}
    assert "def hello" in "".join(segment.text for segment in segments)


def test_message_layout_short_inline_long_indented_and_markdown_blocks():
    ui, output = make_ui(markdown=False)
    ui.task("hello")
    ui.task("first line\nsecond line")
    ui.assistant("one\ntwo", step=1, cost=0)
    ui.final({"submission": "done", "task_status": "completed"}, "")
    text = "\n".join(line.rstrip() for line in output.getvalue().splitlines())
    assert "❯ User: hello" in text
    assert "❯ User:\n\n  first line\n  second line" in text
    assert "◆ Agent:\n\n  one\n  two" in text
    assert "◆ Agent: done\n\ncompleted" in text
    rendered, rendered_output = make_ui()
    rendered.assistant("## Heading\n\n- item", step=1, cost=0)
    assert "◆ Agent:\n" in rendered_output.getvalue() and "  " in rendered_output.getvalue()


def test_wrapped_tool_calls_and_output_keep_two_column_indent():
    stream = StringIO()
    ui = TerminalUI(output=Console(file=stream, width=30, color_system=None))
    ui.tool_call("bash", "word " * 20)
    ui.tool_result({"tool_name": "bash", "returncode": 0, "raw_output": "value " * 20})
    lines = [line for line in stream.getvalue().splitlines() if line.strip()]
    assert len(lines) > 6
    assert all(line.startswith("  ") for line in lines)


def test_message_wrap_uses_current_width_and_chinese_display_cells():
    from litecode_agent.terminal.ui import message_parts

    content = "测试" * 30
    wide = message_parts("agent", content, 169, markdown=False)
    narrow = message_parts("agent", content, 100, markdown=False)
    assert len(wide) == 1 and wide[0].plain == "◆ Agent: " + content
    assert len(narrow) == 3 and narrow[1].plain == ""
