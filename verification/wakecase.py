#!/usr/bin/env python3
"""One case, as in Van den Bleeken et al. (2025, Fig. 3): does HyghWind put a wake behind the BE farms?

    python verification/wakecase.py                      # INIT, LEAD below
    python verification/wakecase.py "2022-02-17 00:00" 24

Runs one forecast per run in RUNS (skipped if already there) from INIT, and maps the wind speed at
INIT + LEAD around the BOZ: one column per run, the difference HyghWind - RegularWeather, and CERRA
for reference. The paper's case is the ALARO 00 UTC run of 17 February 2022 at +24 h, with and
without wind farm parameterization. That date lies in our training period, so this is a look at
what the model learned, not a test. Turbines are drawn as dots, Belgian farm cells as squares.

Writes the forecasts to verification/wakecase/<run>_<init>.nc and the figure to
verification/wakecase_<init>_<lead>h.png. Prints the farm-cell means and the CERRA wind there.
"""

import sys
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from anemoi.datasets import open_dataset
from scipy.spatial import cKDTree

INIT = "2022-02-17 00:00"
LEAD = 24                                              # h, a multiple of 3 up to 36
RUNS = {"RegularWeather": "RegularWeather", "HyghWind": "Wx25CF300NoForcing"}   # label -> training run
VARS = ["ws100", "ws10"]
BOX = (2.2, 4.0, 51.0, 52.2)                           # lon min, lon max, lat min, lat max
DIFF_LIM = None                                        # m/s colour limit of the difference; None = auto
GPU = 0

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "inference"))
import forecast  # noqa: E402
import paths  # noqa: E402


def to_180(lon):
    return (np.asarray(lon, float) + 180.0) % 360.0 - 180.0


def main():
    init = pd.Timestamp(sys.argv[1] if len(sys.argv) > 1 else INIT)
    lead = int(sys.argv[2]) if len(sys.argv) > 2 else LEAD
    vt = init + pd.Timedelta(hours=lead)
    k = paths.locations()
    out_dir = HERE / "wakecase"
    out_dir.mkdir(exist_ok=True)

    files = {}
    with tempfile.TemporaryDirectory(prefix="wakecase_") as tmp:
        for label, run in RUNS.items():
            epochs = forecast.finetune_checkpoints(run)
            ckpt = epochs[max(epochs)]                 # final epoch, as for the paper
            out = out_dir / f"{run}_{init:%Y%m%d%H}.nc"
            if not out.exists():
                forecast.prepare(ckpt)
                print(f"{label}: forecasting {init} with {ckpt.name} ...", flush=True)
                ok, err = forecast.one_forecast(ckpt, init, out, GPU, tmp, k)
                if not ok:
                    raise SystemExit(f"{label}: forecast failed\n{err[-3000:]}")
            files[label] = out
            print(f"{label}: {out.relative_to(ROOT)}")

    truth = open_dataset(k["cerra_power"])
    lat, lon = np.asarray(truth.latitudes, float), to_180(truth.longitudes)
    d2i = {pd.Timestamp(d): i for i, d in enumerate(truth.dates)}
    if vt not in d2i:
        raise SystemExit(f"{vt} not in CERRA")
    cerra = truth[d2i[vt]][[truth.name_to_index[v] for v in VARS + ["u_1000", "v_1000"]], 0, :]

    fields = {}
    for label, f in files.items():
        with xr.open_dataset(f) as ds:
            flat, flon = np.asarray(ds.latitude.values, float), to_180(ds.longitude.values)
            _, t2f = cKDTree(np.c_[flon, flat]).query(np.c_[lon, lat], k=1)
            j = {pd.Timestamp(t): i for i, t in enumerate(ds.time.values)}[vt]
            fields[label] = {v: ds[v].values[j, t2f] for v in VARS}

    tt = pd.read_csv(ROOT / "data" / "power" / "turbines.csv")
    be_t = tt[tt.region == "BE"]
    coslat = np.cos(np.radians(lat.mean()))
    _, tc = cKDTree(np.c_[lon * coslat, lat]).query(np.c_[to_180(be_t.longitude) * coslat, be_t.latitude], k=1)
    be = np.unique(tc)
    box = (lon >= BOX[0]) & (lon <= BOX[1]) & (lat >= BOX[2]) & (lat <= BOX[3])

    iu, iv = len(VARS), len(VARS) + 1
    mu, mv = cerra[iu, be].mean(), cerra[iv, be].mean()
    frm = (np.degrees(np.arctan2(-mu, -mv)) + 360) % 360
    labels = list(RUNS)
    hw, rw = labels[1], labels[0]
    print(f"\nvalid {vt:%Y-%m-%d %H:%M} (+{lead} h); CERRA 1000 hPa wind at the BE farm cells: "
          f"{np.hypot(mu, mv):.1f} m/s from {frm:.0f} deg")
    print(f"{'BE farm cells (mean)':24s}" + "".join(f"{v:>10s}" for v in VARS))
    for name, vals in [("CERRA", {v: cerra[i] for i, v in enumerate(VARS)}), *fields.items()]:
        print(f"{name:24s}" + "".join(f"{vals[v][be].mean():10.2f}" for v in VARS))
    print(f"{hw + ' - ' + rw:24s}" + "".join(f"{(fields[hw][v] - fields[rw][v])[be].mean():10.2f}" for v in VARS))

    cols = [*labels, f"{hw} $-$ {rw}", "CERRA"]
    fig, axs = plt.subplots(len(VARS), len(cols), figsize=(3.6 * len(cols), 3.3 * len(VARS)),
                            layout="constrained", squeeze=False)
    for r, v in enumerate(VARS):
        vals = [fields[rw][v], fields[hw][v], fields[hw][v] - fields[rw][v], cerra[VARS.index(v)]]
        lo = min(x[box].min() for x in (vals[0], vals[1], vals[3]))
        hi = max(x[box].max() for x in (vals[0], vals[1], vals[3]))
        dl = DIFF_LIM or np.abs(vals[2][box]).max()
        for c, (ax, x) in enumerate(zip(axs[r], vals)):
            diff = c == 2
            im = ax.tricontourf(lon[box], lat[box], x[box], levels=np.linspace(-dl, dl, 21) if diff
                                else np.linspace(lo, hi, 21), cmap="RdBu_r" if diff else "viridis", extend="both")
            ax.scatter(be_t.longitude, be_t.latitude, s=1, c="k", lw=0)
            ax.scatter(lon[be], lat[be], s=40, marker="s", facecolors="none", edgecolors="w" if not diff else "k", lw=0.6)
            ax.set(xlim=BOX[:2], ylim=BOX[2:], aspect=1 / coslat)
            ax.set_title(f"{cols[c]}, {v}", fontsize=9)
            if c in (2, 3):
                fig.colorbar(im, ax=axs[r, c] if diff else axs[r, [0, 1, 3]].tolist(), shrink=0.8, label="m/s")
    fig.suptitle(f"Init {init:%Y-%m-%d %H} UTC, +{lead} h (valid {vt:%Y-%m-%d %H} UTC); "
                 f"CERRA wind at the farms from {frm:.0f}$^\\circ$")
    out = HERE / f"wakecase_{init:%Y%m%d%H}_{lead}h.png"
    fig.savefig(out, dpi=150)
    print(f"\nsaved {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
