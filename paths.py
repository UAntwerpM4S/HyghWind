"""External input locations. A gitignored paths.local.yaml overrides them per machine.

Outputs are not listed here: every script writes beside itself.
"""

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent


def load():
    cfg = yaml.safe_load((ROOT / "paths.yaml").read_text())
    local = ROOT / "paths.local.yaml"
    if local.exists():
        cfg.update(yaml.safe_load(local.read_text()) or {})
    return {k: Path(v) for k, v in cfg.items()}
