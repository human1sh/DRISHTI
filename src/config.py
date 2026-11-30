"""Configuration loader and path resolution utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load YAML configuration file."""
    path = Path(config_path) if config_path else PROJECT_ROOT / "configs" / "default.yaml"
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["_project_root"] = str(PROJECT_ROOT)
    return cfg


def resolve_path(cfg: dict[str, Any], rel_or_abs: str | Path) -> Path:
    """Resolve a path relative to project root if not already absolute."""
    p = Path(rel_or_abs)
    if p.is_absolute():
        return p
    return Path(cfg.get("_project_root", PROJECT_ROOT)) / p
