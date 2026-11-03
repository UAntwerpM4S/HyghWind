#!/usr/bin/env python3
"""Does the power transformer gain from more than wind? Same model, with EXTRA added to its inputs.

    python powertransformer/morevars/morevars.py build
    python powertransformer/morevars/morevars.py train narrow
    python powertransformer/morevars/morevars.py apply RegularWeather narrow

powertransformer/train.py and apply.py run unchanged: only their settings are replaced here, so
the model, splits, loss and scoring are those of the wind-only transformer. Compare with
powertransformer/apply.py's score for the same variant; narrow_seed1 gives the seed yardstick.

build needs powertransformer/cerra_cells_BE.nc and adds EXTRA to it, on the same inits and cells.
Everything is written to this folder: cerra_cells_BE.nc, checkpoints/, output/. Delete the folder
to remove the experiment.
"""

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
import zarr

EXTRA = ["t2m", "q_1000", "z_1000"]
CHECK = "ws100"          # read as well, must match the wind-only training set
BLOCK = 512
THREADS = 8

HERE = Path(__file__).resolve().parent
PT = HERE.parent
sys.path[:0] = [str(PT), str(PT.parent)]
import apply  # noqa: E402
import paths  # noqa: E402
import train  # noqa: E402

train.WIND = [*train.WIND, *EXTRA]
train.STANDARDIZE = [*train.STANDARDIZE, *EXTRA]
train.DATA = HERE / "cerra_cells_BE.nc"
train.HERE = HERE
apply.HERE = HERE


def build():
    base = xr.open_dataset(PT / "cerra_cells_BE.nc")
    z = zarr.open(str(paths.locations()["cerra_power"]), mode="r")
    names = list(z.attrs["variables"])
    dates = pd.DatetimeIndex(z["dates"][:])
    cells = base["grid_index"].values
    vidx = [names.index(v) for v in EXTRA + [CHECK]]
    valid = base["init"].values[:, None] + base["lead_time"].values[None].astype("timedelta64[h]")
    rows = dates.get_indexer(valid.ravel()).reshape(valid.shape)
    assert (rows >= 0).all(), "valid times missing from the zarr"
    t0, t1 = int(rows.min()), int(rows.max()) + 1

    def read(a):
        b = min(a + BLOCK, t1)
        return a, z["data"].get_orthogonal_selection((slice(a, b), vidx, 0, cells))

    series = np.empty((t1 - t0, len(vidx), cells.size), np.float32)
    with ThreadPoolExecutor(THREADS) as pool:
        for a, block in pool.map(read, range(t0, t1, BLOCK)):
            series[a - t0:a - t0 + block.shape[0]] = block
            print(f"  read {dates[a]:%Y-%m-%d}", flush=True)
    win = series[rows - t0]                              # (init, lead, var, cell)

    assert np.allclose(win[:, :, -1], base[CHECK].values, equal_nan=True), f"{CHECK} differs from the base set"
    ds = base.assign({v: (("init", "lead_time", "cell"), win[:, :, j]) for j, v in enumerate(EXTRA)})
    ds.to_netcdf(train.DATA)
    tr = ds["split"].values.astype(str) == "train"
    for v in EXTRA:
        x = ds[v].values[tr]
        print(f"{v:8s} train mean {np.nanmean(x):12.4f}  std {np.nanstd(x):10.4f}  finite {np.isfinite(x).mean():.3f}")
    print(f"{CHECK} matches the base set\nwrote {train.DATA.relative_to(PT.parent)}")


def features_checked(wind, static, stats):
    """A unit mismatch between CERRA and the forecasts would not fail, so show it."""
    for j, v in enumerate(train.WIND):
        if v in stats:
            print(f"  {v:8s} train mean {stats[v][0]:12.4f}  forecast mean {np.nanmean(wind[..., j]):12.4f}")
    return train.features(wind, static, stats)


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in ("build", "train", "apply"):
        raise SystemExit(__doc__)
    cmd, sys.argv = sys.argv[1], [sys.argv[0], *sys.argv[2:]]
    if cmd == "build":
        build()
    elif cmd == "train":
        train.main()
    else:
        apply.features = features_checked
        apply.main()


if __name__ == "__main__":
    main()
