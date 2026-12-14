import io
import json
import tarfile
from collections import Counter

import pytest

from litecode_agent.agents.subagent import READ_TOOLS, ReadOnlyAgent
from litecode_agent.environments.local import LocalEnvironment
from litecode_agent.models.test_models import DeterministicModel
from litecode_agent.run.benchmarks.localization import (
    ARMS,
    MODEL,
    extract,
    fingerprint,
    inventory,
    order,
    score,
    targets,
    usage,
)
from litecode_agent.tools import ToolArgumentError, ToolCall, ToolContext, ToolError, get_tools


def test_selection_and_file_ranking():
    tasks = inventory()
    assert len({row["id"] for row in tasks}) == 30
    assert Counter(row["group"] for row in tasks) == {1: 10, 2: 10, 3: 10}
    assert len({row["repo"] for row in tasks[:5]}) == 5
    assert ARMS == {"A": 0, "B": 1, "C": 3}
    gold = targets("--- a/X.py\n+++ b/X.py\n--- a/Y.py\n--- a/README.md\n")
    assert gold == ["X.py", "Y.py"]
    assert score("./X.py\nX.py\n2.py\n3.py\n4.py\n5.py\nY.py", gold) == {
        "predicted": ["X.py", "2.py", "3.py", "4.py", "5.py"],
        "hit1": 1,
        "recall5": 0.5,
    }
    assert score("", gold)["hit1"] == 0 and score("other.py\nX.py\nY.py", gold)["recall5"] == 1


def test_only_regular_snapshot_sources_extracted(tmp_path):
    archive = tmp_path / "repo.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        for name in ("src/app.py", "notes.txt", "link.py", "../escape.py"):
            item = tarfile.TarInfo("project-abc/" + name)
            if name == "link.py":
                item.type = tarfile.SYMTYPE
                item.linkname = "../private"
            else:
                item.size = 4
            tar.addfile(item, io.BytesIO(b"pass"))
    with pytest.raises(ValueError, match="Unexpected"):
        extract(archive, tmp_path / "root", "abc")
    assert (tmp_path / "root/src/app.py").read_text() == "pass"
    assert not (tmp_path / "escape.py").exists() and not (tmp_path / "root/link.py").is_symlink()
    assert not (tmp_path / "root/notes.txt").exists()


def test_delegation_is_opt_in_bounded_and_fails_closed():
    tools = get_tools([{"type": "explore_codebase", "max_workers": 1}])
    assert "explore_codebase" not in get_tools()
    assert get_tools(READ_TOOLS).names == ["search_code", "read_file"]
    assert get_tools(tools.configs).configs == tools.configs
    for tasks in ([], [" "], ["task"] * 4):
        with pytest.raises(ToolArgumentError):
            tools.parse_arguments(ToolCall("1", "explore_codebase", {"tasks": tasks}))
    with pytest.raises(ToolError, match="Seatbelt"):
        tools.execute(ToolCall("1", "explore_codebase", {"tasks": ["inspect"]}), ToolContext(LocalEnvironment()))


def test_last_request_is_reserved_for_the_answer():
    agent = ReadOnlyAgent(
        DeterministicModel(outputs=[]),
        LocalEnvironment(),
        system_template="system",
        instance_template="task",
        step_limit=2,
        tools=get_tools(READ_TOOLS),
    )
    agent.messages = [{"role": "user", "content": "investigate"}]
    assert "tool_choice" not in agent.generation_options(200)
    agent.begin_request()
    assert agent.generation_options(200)["tool_choice"] == "none"
    assert "Final call" in agent.context_messages()[-1]["content"]
    assert len(agent.messages) == 1


def test_prose_and_text_tool_markup_do_not_become_ranked_paths():
    answer = """check `X.py` first
./Y.py
<tool>X.py</tool>
Y.py
Z.py"""
    assert score(answer, ["Y.py"]) == {"predicted": ["Y.py", "Z.py"], "hit1": 1, "recall5": 1.0}
    assert score(answer, ["Y.py"], strict=True)["hit1"] == 0
    assert score("<tool>X.py</tool>", ["X.py"])["predicted"] == []


def test_luna_balanced_order_and_plan_fingerprint(tmp_path):
    assert MODEL["model_name"] == "gpt-6-luna" and MODEL["auth"]["type"] == "chatgpt"
    assert MODEL["model_class"] == "openai_response"
    for index in range(30):
        assert {order(index, repeat) for repeat in range(3)} == {"ABC", "BCA", "CAB"}
    task = {"gold": ["main.py"], "issue": "find"}
    (tmp_path / "main.py").write_text("pass")
    before = fingerprint(task, tmp_path)
    assert fingerprint(task | {"issue": "changed"}, tmp_path) != before
    (tmp_path / "main.py").write_text("print(42)")
    assert fingerprint(task, tmp_path) != before
    (tmp_path / "answers.json").write_text("[]")
    with pytest.raises(ValueError, match="Unexpected workspace"):
        fingerprint(task, tmp_path)


def test_plan_tokens_include_children_and_retries_without_double_counting(tmp_path):
    child = tmp_path / "main.traj.outputs/child.json"
    child.parent.mkdir()
    event = {"usage": {"input_tokens": 20, "output_tokens": 6, "reasoning_tokens": 4, "cache_read_tokens": 8}}
    child.write_text(json.dumps({"model_requests": [event, event]}))
    main = {
        "info": {"config": {"model": MODEL}, "model_stats": {"api_calls": 2, "cost_usd": 0}},
        "response_model": MODEL["model_name"],
        "context_stats": {"compactions": 0},
        "model_requests": [event],
        "exploration": [{"trace": child.name}],
    }
    (tmp_path / "main.traj.json").write_text(json.dumps(main))
    result = usage(tmp_path)
    assert result["cost_usd"] is None and result["cost_source"] == "chatgpt_plan"
    assert (result["calls"], result["attempts"], result["peak_main"]) == (2, 3, 20)
    assert (result["total_tokens"], result["cache_read_tokens"], result["reasoning_tokens"]) == (78, 24, 12)
    child.write_text(json.dumps({"model_requests": [{"status": "failed"}, event]}))
    assert usage(tmp_path)["total_tokens"] is None
    child.unlink()
    assert usage(tmp_path)["input_tokens"] is None


def test_report_refuses_changed_sources_before_overwriting(tmp_path):
    from litecode_agent.run.benchmarks.localization import report

    workspace = tmp_path / "task"
    workspace.mkdir()
    source = workspace / "app.py"
    source.write_text("before")
    task = {"id": "task", "gold": ["app.py"]}
    (tmp_path / "task.json").write_text(json.dumps(task))
    (tmp_path / "plan.json").write_text(
        json.dumps({"ids": ["task"], "fingerprints": [fingerprint(task, workspace)], "repeats": 1})
    )
    original = tmp_path / "summary.json"
    original.write_text("unchanged")
    source.write_text("after")
    with pytest.raises(ValueError, match="frozen plan"):
        report(tmp_path, tmp_path)
    assert original.read_text() == "unchanged"
