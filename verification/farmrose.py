#!/usr/bin/env python3
"""TEMPORARY: wakecase.py SPEED for ONE farm -- the data behind a wake rose of that farm alone.

    python verification/farmrose.py              # FARM below
    python verification/farmrose.py Mermaid

Runs wakecase.speed_bins unchanged, with the 15 Belgian farm cells replaced by the CERRA cells that hold
FARM's turbines (same nearest-cell assignment). So for this farm only:
  sorting     CERRA u/v at 1000 hPa (direction) and ws100 (speed) at the valid time, mean over its cells
  difference  HyghWind - RegularWeather ws100, mean over its cells
Same test-year cases and leads (+3..+36 h) as wakecase.py SPEED. A cell shared with another farm stays in.

Writes verification/farmrose/<FARM>/wakecase_speed.csv (+ the SPEED line plot); the all-farm
verification/wakecase_speed.csv is not touched. For the notebook's rose cell, copy that CSV to
Manuscript/Plotting/Data/wakecase_speed_<FARM>.csv. Delete this file and verification/farmrose/ to remove.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import zarr
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import wakecase as wc  # noqa: E402

FARM = "Norther"


def main():
    farm = sys.argv[1] if len(sys.argv) > 1 else FARM
    k = wc.paths.locations()
    z = zarr.open(str(k["cerra_power"]), mode="r")
    names = list(z.attrs["variables"])
    dates = pd.DatetimeIndex(z["dates"][:])
    lat, lon = np.asarray(z["latitudes"][:], float), wc.to_180(z["longitudes"][:])

    tt = pd.read_csv(wc.ROOT / "data" / "power" / "turbines.csv")
    ft = tt[tt.farm == farm]
    if ft.empty:
        raise SystemExit(f"no turbines for {farm!r}; farms: {', '.join(sorted(tt.farm.unique()))}")
    coslat = np.cos(np.radians(lat.mean()))                       # the assignment of wakecase.main
    _, tc = cKDTree(np.c_[lon * coslat, lat]).query(np.c_[wc.to_180(ft.longitude) * coslat, ft.latitude], k=1)
    cells = np.unique(tc)
    box = np.nonzero((lon >= wc.BOX[0]) & (lon <= wc.BOX[1]) & (lat >= wc.BOX[2]) & (lat <= wc.BOX[3]))[0]
    if not np.isin(cells, box).all():
        raise SystemExit(f"{farm}'s cells are not all inside wakecase.BOX")
    in_box = np.searchsorted(box, cells)

    _, ta = cKDTree(np.c_[lon * coslat, lat]).query(np.c_[wc.to_180(tt.longitude) * coslat, tt.latitude], k=1)
    shared = sorted(set(tt.farm[np.isin(ta, cells)]) - {farm})
    print(f"{farm}: {len(ft)} turbines in {cells.size} CERRA cells"
          + (f" (shared with {', '.join(shared)})" if shared else ""))

    wc.HERE = HERE / "farmrose" / farm                             # speed_bins writes here, not to verification/
    wc.HERE.mkdir(parents=True, exist_ok=True)
    wc.speed_bins(z, names, dates, lon, lat, cells, box, in_box)


if __name__ == "__main__":
    main()
