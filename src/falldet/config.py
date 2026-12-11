"""Đọc config YAML có kế thừa (`_base_`) và ghi đè từ dòng lệnh (`--set a.b=1`)."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Iterable

import yaml


def _deep_update(base: dict, new: dict) -> dict:
    for key, value in new.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _deep_update(base[key], value)
        else:
            base[key] = copy.deepcopy(value)
    return base


def _load(path: Path) -> dict:
    cfg = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    base = cfg.pop("_base_", None)
    if base:
        cfg = _deep_update(_load(path.parent / base), cfg)
    return cfg


def apply_overrides(cfg: dict, overrides: Iterable[str] | None) -> dict:
    """Ghi đè dạng `train.seed=1` hoặc `model.tcn.dilations=[1,2,4]`."""
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"Override phải có dạng key=value, nhận được: {item}")
        key, raw = item.split("=", 1)
        node = cfg
        parts = key.split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = yaml.safe_load(raw)
    return cfg


def load_config(path: str | Path, overrides: Iterable[str] | None = None) -> dict:
    return apply_overrides(_load(Path(path)), overrides)


def save_config(cfg: dict, path: str | Path) -> None:
    Path(path).write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")


def get(cfg: dict, dotted: str, default: Any = None) -> Any:
    node: Any = cfg
    for part in dotted.split("."):
        if not isinstance(node, dict) or part not in node:
            return default
        node = node[part]
    return node
