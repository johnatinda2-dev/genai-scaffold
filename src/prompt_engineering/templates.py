"""Load and render prompt templates from YAML."""

from pathlib import Path
from typing import Any, Dict

import yaml


def load_templates(path: str = "config/prompt_templates.yaml") -> Dict[str, Any]:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def render_template(template_name: str, **kwargs) -> Dict[str, str]:
    """
    Render a named template with variables.
    Returns dict with 'system' and 'user' keys.
    """
    templates = load_templates()
    if template_name not in templates:
        raise KeyError(f"Template '{template_name}' not found")

    tmpl = templates[template_name]
    return {
        "system": tmpl.get("system", "").format(**kwargs),
        "user": tmpl.get("user", "").format(**kwargs),
    }
