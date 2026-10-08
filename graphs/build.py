#!/usr/bin/env python3
"""Build the graph both runs share: graphs/graph.yaml -> graphs/HyghWindgraph.pt.

    python graphs/build.py

Needs data/Anemoidatasets/{cerra,era5}_power.zarr; only their grids are read. Refuses to overwrite
an existing graph, because anemoi-graphs would only log that it skipped the save.
"""

import sys
from pathlib import Path

import yaml
from omegaconf import OmegaConf
from anemoi.graphs.create import GraphCreator
from anemoi.graphs.describe import GraphDescriptor

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import paths  # noqa: E402

k = paths.locations()
out = Path(k["graph"])
if out.exists():
    raise SystemExit(f"{out} exists -- delete it to rebuild")

cfg = OmegaConf.create(paths.resolve(yaml.safe_load((HERE / "graph.yaml").read_text()), k))
GraphCreator(config=cfg).create(save_path=out)
GraphDescriptor(out).describe()
