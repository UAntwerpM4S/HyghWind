#!/usr/bin/env python3
"""Choose the fine-tune epoch: score every epoch of one or more runs on the validation inits.

    python verification/validate.py Wx25CF300NoForcing
    python verification/validate.py Wx25CF300NoForcing RegularWeather

Missing forecasts are produced first with inference/forecast.py. Every epoch is scored on the
same 48 inits, so the comparison is paired. Over leads +3 .. +36 h:

  BE power   MAE of the Belgian total -- capacityfactor x cell capacity, summed over the Belgian
             farm cells -- against the observed total, % of Belgian capacity. Also over leads
             >= LONG_FROM only, where rollout pays.
  BE wind    MAE of ws100 at the Belgian farm cells against CERRA, m/s.
  domain     RMSE of WEATHER_VARS over every inner cell against CERRA.

The validation window is Feb-Jul, a lower-wind half-year: compare epochs and runs, not levels
against the test year. Prints one table per run; saves verification/validate_<runs>.png.
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from anemoi.datasets import open_dataset
from scipy.spatial import cKDTree

SCORE_LEADS = tuple(range(3, 37, 3))
LONG_FROM = 21
WEATHER_VARS = ("z_500", "z_850", "t_850", "q_850", "u_850", "msl", "t2m", "ws100")
REGION = "BE"

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "inference"))
import forecast  # noqa: E402
import paths  # noqa: E402


def to_180(lon):
    return (np.asarray(lon, float) + 180.0) % 360.0 - 180.0


def main():
    runs = sys.argv[1:]
    if not runs:
        raise SystemExit(__doc__)
    k = paths.locations()
    power = ROOT / "data" / "power"
    farms = pd.read_csv(power / "farms.csv")
    turbines = pd.read_csv(power / "turbines.csv")
    obs = pd.read_csv(power / "power_obs.csv", index_col=0, parse_dates=True)
    obs.index = obs.index.tz_convert(None)

    region = farms[farms.region == REGION]
    cap_total = float(region.capacity_mw.sum())
    obs_total = obs[region.farm].sum(axis=1, min_count=len(region))

    truth = open_dataset(k["cerra_power"])
    tlat, tlon = np.asarray(truth.latitudes, float), to_180(truth.longitudes)
    coslat = np.cos(np.radians(tlat.mean()))
    tt = turbines[turbines.farm.isin(region.farm)]
    _, tcell = cKDTree(np.c_[tlon * coslat, tlat]).query(
        np.c_[to_180(tt.longitude) * coslat, tt.latitude.to_numpy()], k=1)
    cell_cap = tt.assign(cell=tcell).groupby("cell").capacity_mw.sum()
    be_cells, be_cap = cell_cap.index.to_numpy(), cell_cap.to_numpy()
    assert abs(be_cap.sum() - cap_total) < 0.5, (be_cap.sum(), cap_total)

    inits = forecast.INITS["validation"]
    vts = sorted({i + pd.Timedelta(hours=h) for i in inits for h in SCORE_LEADS})
    d2i = {pd.Timestamp(d): i for i, d in enumerate(truth.dates)}
    vidx = [truth.name_to_index[v] for v in WEATHER_VARS]
    wx_truth = {vt: truth[d2i[vt]][vidx, 0, :].astype(np.float32) for vt in vts}
    ws_row = WEATHER_VARS.index("ws100")
    print(f"{REGION}: {len(region)} farms, {cap_total:.1f} MW on {be_cells.size} cells | "
          f"{len(inits)} inits, leads +{SCORE_LEADS[0]}..+{SCORE_LEADS[-1]} h, "
          f"{len(vts)} valid times | domain {tlat.size} cells\n")

    t2f, rows = None, []
    for run in runs:
        for epoch, ckpt in forecast.finetune_checkpoints(run).items():
            out_dir = forecast.run(ckpt, "validation")
            p_err, p_long, w_err, scored = [], [], [], 0
            sse, n = np.zeros(len(WEATHER_VARS)), np.zeros(len(WEATHER_VARS))
            for init in inits:
                nc = out_dir / f"forecast_{init:%Y%m%d%H%M%S}.nc"
                if not nc.exists():
                    continue
                scored += 1
                with xr.open_dataset(nc) as f:
                    if t2f is None:
                        flat, flon = np.asarray(f.latitude.values, float), to_180(f.longitude.values)
                        dist, t2f = cKDTree(np.c_[flon, flat]).query(np.c_[tlon, tlat], k=1)
                        assert flat.size == tlat.size and dist.max() < 1e-4, "forecast grid != CERRA grid"
                    times = {pd.Timestamp(t): j for j, t in enumerate(f.time.values)}
                    fwx = np.stack([f[v].values[:, t2f] for v in WEATHER_VARS], 1)
                    fcf = f.capacityfactor.values[:, t2f[be_cells]] if "capacityfactor" in f else None
                for h in SCORE_LEADS:
                    vt = init + pd.Timedelta(hours=h)
                    j = times.get(vt)
                    if j is None:
                        continue
                    d2 = (fwx[j] - wx_truth[vt]) ** 2
                    ok = np.isfinite(d2)
                    sse += np.where(ok, d2, 0).sum(1)
                    n += ok.sum(1)
                    w_err.append(np.nanmean(np.abs(fwx[j, ws_row, be_cells] - wx_truth[vt][ws_row, be_cells])))
                    o = obs_total.get(vt, np.nan)
                    if fcf is not None and np.isfinite(o):
                        e = abs(float(fcf[j] @ be_cap) - o) / cap_total * 100
                        p_err.append(e)
                        if h >= LONG_FROM:
                            p_long.append(e)
            rows.append({"run": run, "epoch": epoch,
                         "power": np.mean(p_err) if p_err else np.nan,
                         "long": np.mean(p_long) if p_long else np.nan,
                         "wind": np.mean(w_err), "inits": scored,
                         **{v: np.sqrt(sse[i] / n[i]) for i, v in enumerate(WEATHER_VARS)}})

    df = pd.DataFrame(rows)
    cols = ["power", "long", "wind", *WEATHER_VARS]
    best = df[cols].min()
    pd.set_option("display.width", 250)
    for run, g in df.groupby("run", sort=False):
        print(f"\n{run}   (* = best over all runs shown)")
        t = g[["epoch", *cols, "inits"]].copy()
        for c in cols:
            t[c] = [f"{v:.4g}{'*' if np.isclose(v, best[c]) else ''}" for v in g[c]]
        print(t.rename(columns={"power": f"{REGION} power %", "long": f"+{LONG_FROM}h %",
                                "wind": f"{REGION} ws100"}).to_string(index=False))

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    for run, g in df.groupby("run", sort=False):
        if g.power.notna().any():
            l, = ax[0].plot(g.epoch, g.power, "o-", ms=3, label=f"{run} all leads")
            ax[0].plot(g.epoch, g.long, "o--", ms=3, color=l.get_color(), label=f"{run} +{LONG_FROM}h")
        ax[1].plot(g.epoch, g.wind, "o-", ms=3, label=run)
        rel = (g[list(WEATHER_VARS)] / best[list(WEATHER_VARS)] - 1).mean(1) * 100
        ax[2].plot(g.epoch, rel, "o-", ms=3, label=run)
    ax[0].set(xlabel="epoch", ylabel=f"{REGION} power MAE [% of capacity]", title=f"{REGION} power")
    ax[1].set(xlabel="epoch", ylabel="ws100 MAE [m/s]", title=f"{REGION} farm-cell wind")
    ax[2].set(xlabel="epoch", ylabel="mean RMSE above best [%]", title="whole-domain weather")
    for a in ax:
        a.grid(alpha=0.3)
        if a.lines:
            a.legend(fontsize=7)
    fig.tight_layout()
    out = HERE / f"validate_{'_'.join(runs)}.png"
    fig.savefig(out, dpi=150)
    print(f"\nsaved {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
