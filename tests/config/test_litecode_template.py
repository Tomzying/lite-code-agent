from jinja2 import StrictUndefined, Template

from litecode_agent.config import get_config_from_spec


def test_litecode_observation_preserves_invisible_unicode_without_json_escaping():
    template = get_config_from_spec("litecode.yaml")["model"]["observation_template"]
    content = Template(template, undefined=StrictUndefined).render(
        output={"returncode": 0, "output": "alpha\u200bbeta\u2060gamma", "exception_info": ""}
    )
    assert "alpha\u200bbeta\u2060gamma" in content
    assert r"\u200b" not in content and r"\u2060" not in content
