"""Config loading. YAML in, attribute-style access out."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs" / "default.yaml"


class Cfg(dict):
    """A dict whose nested dicts can be read as attributes: cfg.asr.model_size."""

    def __getattr__(self, key: str) -> Any:
        try:
            value = self[key]
        except KeyError as exc:
            raise AttributeError(key) from exc
        return Cfg(value) if isinstance(value, dict) else value


def _deep_merge(base: dict, override: dict) -> dict:
    out = dict(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def load_config(path: str | Path | None = None) -> Cfg:
    """Load the default config, then deep-merge an optional override file on top."""
    with open(DEFAULT_CONFIG) as f:
        data = yaml.safe_load(f)
    if path and Path(path).resolve() != DEFAULT_CONFIG.resolve():
        with open(path) as f:
            data = _deep_merge(data, yaml.safe_load(f) or {})
    return Cfg(data)


def path_of(cfg: Cfg, key: str) -> Path:
    """Resolve one of the cfg.paths entries against the repo root."""
    p = Path(cfg["paths"][key])
    return p if p.is_absolute() else ROOT / p
