#!/usr/bin/env python3
"""Launch one training stage: training/RUN/STAGE.yaml, output in training/RUN/STAGE/.

    python training/train.py RegularWeather pretrain
    python training/train.py Wx25CF300NoForcing finetune --warm-start <pretrain checkpoint>
    python training/train.py Wx25CF300NoForcing finetune --warm-start <pretrain checkpoint> --seed 2

Seed 1 (the default) writes to training/RUN/STAGE/; any other seed to training/RUN/STAGE_sSEED/,
which must not exist yet. Fills the config's "@key@" paths (paths.locations(), plus run_root and warm_start), writes the
resolved config to training/RUN/STAGE/logs/config.yaml, and replaces this process with
anemoi-training. The environment it sets is part of the recipe: this directory on PYTHONPATH
(cf_head, combined_loss, masked_forecaster), the seed, and mlflow's file store.
"""

import argparse
import os
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import paths  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("run")
ap.add_argument("stage")
ap.add_argument("--warm-start", type=Path)
ap.add_argument("--seed", type=int, default=1)   # ANEMOI_BASE_SEED; anemoi stores values < 1000 multiplied by 1000
a = ap.parse_args()

recipe = HERE / a.run / f"{a.stage}.yaml"
text = recipe.read_text()
warm = '"@warm_start@"' in text
if warm and a.warm_start is None:
    raise SystemExit(f"{recipe.name} warm-starts: pass --warm-start <checkpoint>")
if not warm and a.warm_start is not None:
    raise SystemExit(f"{recipe.name} trains from scratch: --warm-start does not apply")
if warm and not a.warm_start.is_file():
    raise SystemExit(f"no checkpoint at {a.warm_start}")

root = HERE / a.run / (a.stage if a.seed == 1 else f"{a.stage}_s{a.seed}")
if a.seed != 1 and root.exists():
    raise SystemExit(f"{root} exists: refusing to overwrite seed {a.seed}")
k =paths.locations() | {"run_root": str(root)}
if warm:
    k["warm_start"] = str(a.warm_start.resolve())
for key in ("cerra_power", "era5_power", "graph"):
    if not Path(k[key]).exists():
        raise SystemExit(f"{key} not built: {k[key]}")

cfg = paths.resolve(yaml.safe_load(text), k)
logs = root / "logs"
logs.mkdir(parents=True, exist_ok=True)
(logs / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
print(f"{a.run}/{root.name}: config -> {logs / 'config.yaml'}, seed {a.seed}")

env = dict(os.environ,
           PYTHONPATH=os.pathsep.join(filter(None, [str(HERE), os.environ.get("PYTHONPATH")])),
           ANEMOI_BASE_SEED=str(a.seed),
           MLFLOW_ALLOW_FILE_STORE="true")
os.chdir(root)
os.execvpe("anemoi-training", ["anemoi-training", "train", f"--config-path={logs}", "--config-name=config"], env)
