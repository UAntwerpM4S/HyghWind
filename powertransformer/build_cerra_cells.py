#!/usr/bin/env python3
"""Training set for the power transformer: CERRA analysis wind and observed capacity factor at the BE cells.

    python powertransformer/build_cerra_cells.py

Writes powertransformer/cerra_cells_BE.nc. CERRA wind is laid out as if it were a forecast -- one
window of leads 0 .. +36 h per 3-hourly init -- so the model trains on exactly the shape it is
later applied to. The target is the dataset's own capacityfactor, i.e. build_power.py's
end-labelled cell capacity factor; NaN where any farm in the cell is missing.

Lead 0 (the init) is in the window because the end-labelled target at +3 h is the mean over
[init, init+3h): without the wind at the init the first position cannot see half its window.

    train  valid times 2020-01-01 .. 2024-01-31   (the LAM's fine-tune years)
    val    valid times 2024-02-01 .. 2024-07-31   (the LAM's validation window)

An init belongs to a split only if its whole window does; the few whose window crosses the
boundary are kept as "unused", so no valid time is seen by both splits.
"""

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
import zarr
from scipy.spatial import cKDTree

WIND = ["ws100", "ws10", "wdir100_cos", "wdir100_sin", "wdir10_cos", "wdir10_sin"]
LEADS = np.arange(0, 37, 3)
SPLITS = {"train": ("2020-01-01 00:00", "2024-01-31 21:00"),
          "val": ("2024-02-01 00:00", "2024-07-31 21:00")}       # valid-time windows
REGION = "BE"
BLOCK = 512
THREADS = 8

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
import paths  # noqa: E402


def to_180(lon):
    return (np.asarray(lon, float) + 180.0) % 360.0 - 180.0


def main():
    z = zarr.open(str(paths.locations()["cerra_power"]), mode="r")
    names = list(z.attrs["variables"])
    dates = pd.DatetimeIndex(z["dates"][:])
    lat, lon = np.asarray(z["latitudes"][:], float), to_180(z["longitudes"][:])

    farms = pd.read_csv(ROOT / "data" / "power" / "farms.csv")
    tt = pd.read_csv(ROOT / "data" / "power" / "turbines.csv")
    tt = tt[tt.farm.isin(farms[farms.region == REGION].farm)]
    coslat = np.cos(np.radians(lat.mean()))
    _, cell = cKDTree(np.c_[lon * coslat, lat]).query(
        np.c_[to_180(tt.longitude) * coslat, tt.latitude.to_numpy()], k=1)
    cells = np.unique(cell)

    first, last = pd.Timestamp(SPLITS["train"][0]), pd.Timestamp(SPLITS["val"][1])
    inits = pd.date_range(first, last - pd.Timedelta(hours=int(LEADS[-1])), freq="3h")
    t0 = dates.get_loc(inits[0])
    t1 = dates.get_loc(inits[-1] + pd.Timedelta(hours=int(LEADS[-1]))) + 1
    vidx = [names.index(v) for v in WIND + ["capacityfactor"]]

    def read(a):
        b = min(a + BLOCK, t1)
        return a, z["data"].get_orthogonal_selection((slice(a, b), vidx, 0, cells))

    series = np.empty((t1 - t0, len(vidx), cells.size), np.float32)
    with ThreadPoolExecutor(THREADS) as pool:
        for a, block in pool.map(read, range(t0, t1, BLOCK)):
            series[a - t0:a - t0 + block.shape[0]] = block
            print(f"  read {dates[a]:%Y-%m-%d} .. {dates[min(a + BLOCK, t1) - 1]:%Y-%m-%d}", flush=True)

    static = z["data"].get_orthogonal_selection(
        (0, [names.index("capacity"), names.index("turbinecount")], 0, cells))
    rows = np.asarray([[dates.get_loc(i + pd.Timedelta(hours=int(h))) - t0 for h in LEADS] for i in inits])
    win = series[rows]                                   # (init, lead, var, cell)
    lo, hi = inits + pd.Timedelta(hours=int(LEADS[0])), inits + pd.Timedelta(hours=int(LEADS[-1]))
    split = np.full(inits.size, "unused", dtype="<U6")
    for s, (a, b) in SPLITS.items():
        split[(lo >= pd.Timestamp(a)) & (hi <= pd.Timestamp(b))] = s

    ds = xr.Dataset(
        {**{v: (("init", "lead_time", "cell"), win[:, :, j]) for j, v in enumerate(WIND)},
         "cf_obs": (("init", "lead_time", "cell"), win[:, :, -1]),
         "cap_cell": ("cell", static[0].astype(np.float64)),
         "turbinecount": ("cell", static[1].astype(np.float64)),
         "split": ("init", split)},
        coords={"init": inits, "lead_time": LEADS, "cell": np.arange(cells.size),
                "cell_lat": ("cell", lat[cells]), "cell_lon": ("cell", lon[cells]),
                "grid_index": ("cell", cells)},
        attrs={"source": str(paths.locations()["cerra_power"]), "region": REGION,
               "target": "capacityfactor of the dataset: end-labelled, mean over [t-3h, t)"})
    out = HERE / f"cerra_cells_{REGION}.nc"
    ds.to_netcdf(out)

    cap = float(static[0].sum())
    ref = float(farms[farms.region == REGION].capacity_mw.sum())
    print(f"\n{REGION}: {cells.size} cells, {cap:.1f} MW (farms.csv {ref:.1f})")
    print(f"  unused {(split == 'unused').sum()} inits whose window crosses the split boundary")
    for s in ("train", "val"):
        m = split == s
        print(f"  {s:5s} {m.sum():6d} inits {inits[m][0]:%Y-%m-%d %H}h .. {inits[m][-1]:%Y-%m-%d %H}h | "
              f"target finite {np.isfinite(win[m, :, -1]).mean():.3f}")
    print(f"wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
