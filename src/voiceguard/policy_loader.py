from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from voiceguard.models import PolicySet

DEFAULT_POLICY_PATH = Path(__file__).resolve().parent / "policies.yaml"


def load_policy_set(source: str | Path | dict[str, Any] | None = None) -> PolicySet:
    """Load and validate a declarative policy set from YAML or an in-memory dict."""
    if isinstance(source, dict):
        return PolicySet.model_validate(source)

    path = Path(source) if source is not None else DEFAULT_POLICY_PATH
    with path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    return PolicySet.model_validate(raw)
