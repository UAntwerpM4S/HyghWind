"""External input locations, and where each stage writes what a later stage reads.

paths.yaml lists the inputs that live outside the repo; a gitignored paths.local.yaml overrides
them per machine. locations() adds the outputs, which always sit beside the script that writes
them. Recipes and configs name any of these as "@key@", filled in by resolve().
"""

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent


def load():
    """The `external` inputs of paths.yaml (after paths.local.yaml), with ${root} filled in."""
    cfg = yaml.safe_load((ROOT / "paths.yaml").read_text())
    local = ROOT / "paths.local.yaml"
    if local.exists():
        cfg.update(yaml.safe_load(local.read_text()) or {})
    root = str(cfg.get("root", ROOT))
    return {k: Path(str(v).replace("${root}", root)) for k, v in cfg.get("external", {}).items()}


def locations():
    k = {n: str(p) for n, p in load().items()}
    for g in ("cerra", "era5"):
        k[f"src_{g}"] = str(ROOT / "data" / "power" / f"power_{g}_src.zarr")
        k[f"poweronly_{g}"] = str(ROOT / "data" / "Anemoidatasets" / f"poweronly_{g}.zarr")
        k[f"{g}_power"] = str(ROOT / "data" / "Anemoidatasets" / f"{g}_power.zarr")
    k["graph"] = str(ROOT / "graphs" / "HyghWindgraph.pt")
    return k


def resolve(node, k):
    if isinstance(node, dict):
        out = {key: resolve(v, k) for key, v in node.items()}
        if out.get("drop") == []:
            del out["drop"]
        return out
    if isinstance(node, list):
        return [resolve(v, k) for v in node]
    if isinstance(node, str) and len(node) > 2 and node[0] == node[-1] == "@":
        return k[node[1:-1]]
    return node
