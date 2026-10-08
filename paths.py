"""Resolve paths.yaml. A gitignored paths.local.yaml overrides it per machine."""

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent


def _merge(base, over):
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _merge(base[k], v)
        else:
            base[k] = v
    return base


def _resolve(obj, root):
    if isinstance(obj, dict):
        return {k: _resolve(v, root) for k, v in obj.items()}
    return Path(str(obj).replace("${root}", root)) if isinstance(obj, str) else obj


def load():
    cfg = yaml.safe_load((ROOT / "paths.yaml").read_text())
    local = ROOT / "paths.local.yaml"
    if local.exists():
        _merge(cfg, yaml.safe_load(local.read_text()) or {})
    root = Path(cfg["root"])
    cfg = _resolve(cfg, str(root if root.is_absolute() else ROOT / root))
    cfg["repo"] = ROOT
    return cfg
