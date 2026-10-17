"""Agent implementations for lite-code-agent."""

import copy
import importlib

from litecode_agent import Agent, Environment, Model
from litecode_agent.tools import ToolRegistry

_AGENT_MAPPING = {
    "default": "litecode_agent.agents.default.DefaultAgent",
    "interactive": "litecode_agent.agents.interactive.InteractiveAgent",
}


def get_agent_class(spec: str) -> type[Agent]:
    full_path = _AGENT_MAPPING.get(spec, spec)
    try:
        module_name, class_name = full_path.rsplit(".", 1)
        module = importlib.import_module(module_name)
        return getattr(module, class_name)
    except (ValueError, ImportError, AttributeError):
        msg = f"Unknown agent type: {spec} (resolved to {full_path}, available: {_AGENT_MAPPING})"
        raise ValueError(msg)


def get_agent(
    model: Model, env: Environment, config: dict, *, tools: ToolRegistry | None = None, default_type: str = ""
) -> Agent:
    config = copy.deepcopy(config)
    agent_class = get_agent_class(config.pop("agent_class", default_type))
    return agent_class(model, env, tools=tools, **config)
