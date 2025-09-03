import json
import os
from typing import Any, Dict


def load_run_cfg(path: str) -> Dict[str, Any]:
    """Load a simple run config.
    Supports YAML if PyYAML is installed; otherwise JSON if .json,
    otherwise raises a helpful error.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Run config not found: {path}")
    # JSON first if suffix matches
    if path.lower().endswith(".json"):
        with open(path, "r") as f:
            return json.load(f)
    # Try YAML
    try:
        import yaml  # type: ignore

        with open(path, "r") as f:
            data = yaml.safe_load(f)
        if data is None:
            data = {}
        return data
    except Exception as e:
        raise RuntimeError(
            f"To use YAML run config, please install PyYAML: pip install pyyaml. Error: {e}"
        )

