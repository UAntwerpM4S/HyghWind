#!/usr/bin/env python3
"""Build the anemoi datasets. Each recipe NAME.yaml in this directory becomes NAME.zarr here.

    python data/Anemoidatasets/build.py                 # poweronly_{cerra,era5}, then {cerra,era5}_power
    python data/Anemoidatasets/build.py cerra_power     # one recipe by name

Recipes name their inputs "@key@": a paths.yaml entry, src_{cerra,era5} (data/power), or a dataset
built here. Training reads cerra_power.zarr (inner) and era5_power.zarr (outer).

cerra_weather / era5_weather are not built by default: paths.yaml points at reused copies, which
carry four stale power variables from an earlier recipe revision. The joins drop whichever of
those are present, so a weather dataset rebuilt here joins the same way.

Every output is checked against the dataset it must align with: same dates, same grid in the same
order, and for the power datasets the farm cells equal to data/power's source zarr.
"""

import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import xarray as xr
import yaml
from anemoi.datasets import open_dataset

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
import paths  # noqa: E402

DEFAULT = ["poweronly_cerra", "poweronly_era5", "cerra_power", "era5_power"]
STALE = ["power", "capacity", "turbinecount", "turbinemask"]
POWER = ["power", "capacityfactor", "capacity", "turbinecount", "turbmask"]


def keys():
    k = {n: str(p) for n, p in paths.load().items()}
    for g in ("cerra", "era5"):
        k[f"src_{g}"] = str(ROOT / "data" / "power" / f"power_{g}_src.zarr")
        k[f"poweronly_{g}"] = str(HERE / f"poweronly_{g}.zarr")
        if Path(k[f"{g}_weather"]).exists():
            k[f"stale_{g}"] = [v for v in STALE if v in open_dataset(k[f"{g}_weather"]).variables]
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


def check(name, k):
    g = "cerra" if "cerra" in name else "era5"
    ds = open_dataset(HERE / f"{name}.zarr")
    if name.endswith("_weather"):
        print(f"  {name}: {len(ds.dates)} dates x {ds.shape[-1]} cells, {len(ds.variables)} variables")
        return
    ref = open_dataset(k[f"{g}_weather"])
    assert np.array_equal(ds.dates, ref.dates), f"{name}: dates differ from {g}_weather"
    assert np.allclose(ds.latitudes, ref.latitudes) and np.allclose(ds.longitudes, ref.longitudes), \
        f"{name}: grid differs from {g}_weather, or the same cells in a different order"

    if name.startswith("poweronly"):
        assert set(ds.variables) == set(POWER), f"{name}: {ds.variables}"
    else:
        expect = (set(ref.variables) - set(STALE)) | set(POWER)
        assert set(ds.variables) == expect, f"{name}: {sorted(set(ds.variables) ^ expect)}"

    src = xr.open_zarr(k[f"src_{g}"], consolidated=False)
    t = len(ds.dates) // 2
    want = src.capacityfactor.isel(time=t).values
    got = ds[t][ds.name_to_index["capacityfactor"], 0]
    assert np.array_equal(np.isfinite(got), np.isfinite(want)) and np.allclose(got, want, equal_nan=True), \
        f"{name}: capacityfactor at {ds.dates[t]} differs from {Path(k[f'src_{g}']).name}"
    print(f"  {name}: {len(ds.dates)} dates x {ds.shape[-1]} cells, {len(ds.variables)} variables | "
          f"grid and dates match {g}_weather | capacityfactor at {str(ds.dates[t])[:16]} matches source "
          f"({int(np.isfinite(got).sum())} valid cells)")


def main():
    names = sys.argv[1:] or DEFAULT
    k = keys()
    for name in names:
        out = HERE / f"{name}.zarr"
        recipe = resolve(yaml.safe_load((HERE / f"{name}.yaml").read_text()), k)
        print(f"[{name}] -> {out}")
        with tempfile.NamedTemporaryFile("w", suffix=".yaml", dir=HERE, prefix=f".{name}.") as f:
            yaml.safe_dump(recipe, f, sort_keys=False)
            f.flush()
            subprocess.run(["anemoi-datasets", "create", f.name, str(out)], check=True)
        check(name, k)


if __name__ == "__main__":
    main()
