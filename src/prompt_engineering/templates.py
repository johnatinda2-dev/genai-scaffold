"""Load and validate reusable text templates without attribute traversal."""
from string import Formatter
import re

from src.handlers.error_handler import ConfigError, InputError
from src.llm.utils import load_yaml


def _fields(value):
    if not isinstance(value, str) or len(value) > 32768:
        raise ConfigError("Template must be bounded text.")
    try:
        parts = list(Formatter().parse(value))
    except ValueError:
        raise ConfigError("Malformed template placeholders.") from None
    fields = set()
    for _, field, spec, conversion in parts:
        if field is not None:
            if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", field) or spec or conversion:
                raise ConfigError("Only simple named template placeholders are allowed.")
            fields.add(field)
    return fields


def load_templates(path=None):
    result = load_yaml(path, "prompt_templates.yaml")
    for key, value in result.items():
        if not isinstance(key, str) or not isinstance(value, dict) or set(value) != {"system", "user"}:
            raise ConfigError("Every template must contain system and user text.")
        for prompt in value.values():
            _fields(prompt)
    return result


def render_template(template_name: str, *, path=None, **kwargs):
    templates = load_templates(path)
    if template_name not in templates:
        raise InputError("Unknown prompt template.")
    template = templates[template_name]
    expected = _fields(template["system"]) | _fields(template["user"])
    if set(kwargs) != expected or not all(isinstance(v, str) for v in kwargs.values()):
        raise InputError("Template variables must be exactly the required text fields.")
    if sum(len(v.encode("utf-8")) for v in kwargs.values()) > 65536:
        raise InputError("Template variables too large.")
    result = {k: v.format(**kwargs) for k, v in template.items()}
    if sum(len(v.encode("utf-8")) for v in result.values()) > 65536:
        raise InputError("Rendered template too large.")
    return result
