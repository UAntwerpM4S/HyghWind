#!/usr/bin/env python3
"""One farm up close: its cells, the wake case as a time series, and the wind bias per direction.

    python verification/norther.py

Wind is taken at the CERRA cell nearest the mean position of the farm's turbines. Power is the farm's:
observed MW / capacity; the head as the capacity-weighted mean of cf over the farm's cells (a cell
shared with another farm carries both farms' power); the measured curve of verification/power.py at
the farm's window-mean wind; the power transformer (PT_VARIANT) on each run's wind, as in
powertransformer/apply.py, capacity-weighted like the head. Wind is instantaneous, power end-labelled:
mean over [t-3h, t).

The bias is forecast - CERRA ws100 at that cell over the test year, every lead in wakecase.ALL_LEADS,
per sector of the CERRA 1000 hPa wind at that cell. INIT is in the training period of both models, the
curve and the transformer. Saves verification/norther_timeseries.png and norther_bias.png.
"""

import sys
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import xarray as xr
import zarr
from scipy.spatial import cKDTree

import power as pw
import wakecase as wc

FARM = "Norther"
INIT = "2022-02-17 00:00"
LEADS = list(range(0, 37, 3))
REGION = "BE"
PT_VARIANT = "narrow"
COLOUR = {"RegularWeather": "black", "HyghWind": "tab:blue", "CERRA": "tab:orange", "Observed": "tab:green"}
PT_STYLE = {"RegularWeather": ("-", "^"), "HyghWind": ("--", "v")}

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT), str(ROOT / "powertransformer")]
import forecast  # noqa: E402
import paths  # noqa: E402
from model import TemporalTransformer  # noqa: E402
from train import ckpt_path, features  # noqa: E402


def composition(z, names, lat, lon, farms, cells, G, f):
    """Print the farm's cells and who shares them; return the grid index of the cell at its midpoint."""
    tt = pd.read_csv(ROOT / "data" / "power" / "turbines.csv")
    tt = tt[tt.farm == FARM]
    coslat = np.cos(np.radians(lat.mean()))
    tree = cKDTree(np.c_[lon * coslat, lat])
    mlon, mlat = wc.to_180(tt.longitude).mean(), tt.latitude.mean()
    mid = int(tree.query([mlon * coslat, mlat], k=1)[1])
    _, tc = tree.query(np.c_[wc.to_180(tt.longitude) * coslat, tt.latitude.to_numpy()], k=1)
    static = z["data"].get_orthogonal_selection((0, [names.index("capacity"), names.index("turbinecount")], 0, cells))

    print(f"{FARM}: {len(tt)} turbines, {tt.capacity_mw.sum():.1f} MW, midpoint {mlon:.3f} E {mlat:.3f} N")
    print(f"midpoint cell {mid} at {lon[mid]:.3f} E {lat[mid]:.3f} N, {(tc == mid).sum()} of the farm's turbines\n")
    print(f"{'cell':>7s} {'lon':>6s} {'lat':>7s} {'turbines':>8s} {'MW':>7s} {'share':>6s} "
          f"{'cell MW':>8s} {'cell turbines':>13s}  farms in the cell (MW)")
    for j in np.nonzero(G[f])[0]:
        who = ", ".join(f"{n} {mw:.1f}" for n, mw in zip(farms.farm, G[:, j]) if mw > 0)
        tag = "  <- midpoint" if cells[j] == mid else ""
        print(f"{cells[j]:7d} {lon[cells[j]]:6.3f} {lat[cells[j]]:7.3f} {(tc == cells[j]).sum():8d} {G[f, j]:7.1f} "
              f"{G[f, j] / G[f].sum():6.1%} {static[0, j]:8.1f} {static[1, j]:13.0f}  {who}{tag}")
    return mid


def curve_power(farm_ws, curve, cap):
    """% of capacity from the curve at the window-mean wind; NaN at the first time, which has no window."""
    out = np.full(farm_ws.shape, np.nan)
    out[1:] = np.interp(0.5 * (farm_ws[:-1] + farm_ws[1:]), *curve, left=0.0, right=curve[1][-1]) / cap * 100
    return out


def transformer_power(ds, use, at_cells, ck, model, weights):
    """% of capacity, capacity-weighted over the farm's cells; NaN at lead 0, as in apply.py."""
    wind = np.stack([ds[v].values[use][:, at_cells] for v in ck["wind"]], -1)[None]
    X = features(wind, np.stack([ck["cap_cell"], ck["turbinecount"]], 1), ck["stats"])[0]
    with torch.no_grad():
        pred = model(torch.from_numpy(X.transpose(1, 0, 2).copy())).numpy()
    out = np.clip(pred.T, 0, 1) @ weights * 100
    out[np.asarray(ck["leads"]) == 0] = np.nan
    return out


def timeseries(z, names, dates, lat, lon, farms, cells, W, f, mid, k):
    ck = torch.load(ckpt_path(PT_VARIANT), map_location="cpu", weights_only=False)
    assert np.array_equal(ck["grid_index"], cells), "transformer cells differ from the farm cells"
    assert list(ck["leads"]) == LEADS, "transformer leads differ from LEADS"
    model = TemporalTransformer(input_dim=ck["input_dim"], **ck["model"])
    model.load_state_dict(ck["state_dict"])
    model.eval()
    print(f"\ntransformer {PT_VARIANT}, epoch {ck['epoch']}")

    init = pd.Timestamp(INIT)
    vts = pd.DatetimeIndex([init + pd.Timedelta(hours=h) for h in LEADS])
    cap = float(farms.capacity_mw.iloc[f])
    obs = pd.read_csv(ROOT / "data" / "power" / "power_obs.csv", index_col=0, parse_dates=True)
    obs.index = obs.index.tz_convert(None)
    curve = pw.fit_curves(z, names, dates, cells, W, obs, farms)[f]

    rows = [dates.get_loc(t) for t in vts]
    point = z["data"].get_orthogonal_selection(
        (rows, [names.index(v) for v in ("ws100", "u_1000", "v_1000")], 0, [mid]))[..., 0]
    frm = wc.sector_of(point[:, 1], point[:, 2])[1]
    wind = {"CERRA": point[:, 0]}
    farm_ws = {"CERRA": z["data"].get_orthogonal_selection((rows, names.index("ws100"), 0, cells)) @ W[f]}
    head = None
    pt = {}

    ckpts = {}
    for label, run in wc.RUNS.items():
        epochs = forecast.finetune_checkpoints(run)
        ckpts[label] = epochs[max(epochs)]
        forecast.prepare(ckpts[label])
    with tempfile.TemporaryDirectory(prefix="norther_") as tmp:
        for label, run in wc.RUNS.items():
            path = wc.forecast_file(run, ckpts[label], init, tmp, k)
            at_cells = pw.grid_map(path, lat[cells], lon[cells])
            at_mid = pw.grid_map(path, lat[[mid]], lon[[mid]])[0]
            with xr.open_dataset(path) as ds:
                pos = {pd.Timestamp(t): j for j, t in enumerate(ds.time.values)}
                use = [pos[t] for t in vts]
                ws = ds["ws100"].values[use]
                wind[label] = ws[:, at_mid]
                farm_ws[label] = ws[:, at_cells] @ W[f]
                pt[label] = transformer_power(ds, use, at_cells, ck, model, W[f])
                if "capacityfactor" in ds:
                    head = ds["capacityfactor"].values[use][:, at_cells] @ W[f] * 100
                    head[np.asarray(LEADS) == 0] = np.nan

    seen = obs[FARM].reindex(vts).to_numpy(float) / cap * 100
    power = {f"Curve on {lab} wind": curve_power(ws, curve, cap) for lab, ws in farm_ws.items()}
    hw, rw = "HyghWind", "RegularWeather"
    print(f"\ninit {init:%Y-%m-%d %H} UTC; ws100 at the midpoint cell (m/s); {FARM} power (% of {cap:.1f} MW)")
    print(f"{'lead':>4s} {'valid':>14s} {'from':>5s} {'CERRA':>6s} {rw[:7]:>7s} {hw[:7]:>7s} {'H-R':>6s} {'obs':>6s} {'head':>6s} "
          + " ".join(f"{'curve ' + lab[:3]:>9s}" for lab in farm_ws) + " "
          + " ".join(f"{'trans ' + lab[:3]:>9s}" for lab in pt))
    for j, h in enumerate(LEADS):
        print(f"{h:4d} {vts[j]:%d %b %H:%M} {frm[j]:5.0f} {wind['CERRA'][j]:6.2f} {wind[rw][j]:7.2f} {wind[hw][j]:7.2f} "
              f"{wind[hw][j] - wind[rw][j]:+6.2f} {seen[j]:6.1f} {head[j]:6.1f} "
              + " ".join(f"{p[j]:9.1f}" for p in power.values()) + " "
              + " ".join(f"{p[j]:9.1f}" for p in pt.values()))

    fig, axs = plt.subplots(3, 1, figsize=(9, 9), sharex=True, layout="constrained",
                            gridspec_kw={"height_ratios": [3, 3, 1]})
    for lab, ws in wind.items():
        axs[0].plot(vts, ws, color=COLOUR[lab], marker="o", ms=4, label=lab)
    axs[0].set(ylabel="ws100 at the midpoint cell (m/s)", title=f"{FARM}, init {init:%Y-%m-%d %H} UTC")
    axs[1].plot(vts, seen, color=COLOUR["Observed"], marker="o", ms=4, label="Observed")
    axs[1].plot(vts, head, color=COLOUR[hw], marker="D", ms=4, label="HyghWind head")
    for lab, p in zip(farm_ws, power.values()):
        axs[1].plot(vts, p, color=COLOUR[lab], ls="--", marker="s", ms=3, label=f"Curve on {lab} wind")
    for lab, p in pt.items():
        axs[1].plot(vts, p, color="tab:red", ls=PT_STYLE[lab][0], marker=PT_STYLE[lab][1], ms=4,
                    label=f"Transformer on {lab} wind")
    axs[1].set(ylabel="power (% of capacity)")
    axs[2].plot(vts, frm, color=COLOUR["CERRA"], ls="none", marker="o", ms=4)
    axs[2].set(ylabel="CERRA wind from (deg)", ylim=(0, 360), yticks=[0, 90, 180, 270, 360], xlabel="valid time (UTC)")
    axs[2].xaxis.set_major_formatter(mdates.DateFormatter("%d %b\n%H:%M"))
    for ax in axs:
        ax.grid(alpha=0.3)
    for ax in axs[:2]:
        ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1))
    out = HERE / "norther_timeseries.png"
    fig.savefig(out, dpi=150)
    print(f"\nsaved {out.relative_to(ROOT)}")


def bias_by_direction(z, names, dates, lat, lon, mid):
    m = np.array([mid])
    found, common, inits, x, d2i, t2f = wc.test_cases(z, names, dates, lon, lat, m, m)
    sec = wc.sector_of(x[:, 0], x[:, 1])[0]
    S = len(wc.SECTORS)
    err = {lab: np.zeros(S) for lab in wc.RUNS}
    sq = {lab: np.zeros(S) for lab in wc.RUNS}
    cnt = {lab: np.zeros(S) for lab in wc.RUNS}
    truth = np.zeros(S)
    for label in wc.RUNS:
        for i, ws in wc.iter_cases(label, found, common, inits, d2i, t2f):
            e = ws[0] - x[i, 2]
            err[label][sec[i]] += e
            sq[label][sec[i]] += e ** 2
            cnt[label][sec[i]] += 1
            if label == list(wc.RUNS)[0]:
                truth[sec[i]] += x[i, 2]
    rw, hw = list(wc.RUNS)
    assert np.array_equal(cnt[rw], cnt[hw]), "unpaired cases"
    n = cnt[rw]

    def row(name, count, t, er, eh, sr, sh):
        br, bh = er / count, eh / count
        print(f"{name:>5s} {int(count):7d} {count / n.sum():6.1%} {t / count:6.2f} {br:8.3f} {bh:8.3f} {bh - br:8.3f} "
              f"{100 * br / (t / count):7.1f} {100 * bh / (t / count):7.1f} {np.sqrt(sr / count):7.3f} {np.sqrt(sh / count):7.3f}")

    print(f"\nws100 forecast - CERRA at the midpoint cell, test year, {len(common)} inits, "
          f"leads {wc.ALL_LEADS[0]}..{wc.ALL_LEADS[-1]} h, by CERRA 1000 hPa wind at that cell")
    print(f"{'from':>5s} {'cases':>7s} {'share':>6s} {'CERRA':>6s} {'bias R':>8s} {'bias H':>8s} {'H-R':>8s} "
          f"{'R %':>7s} {'H %':>7s} {'RMSE R':>7s} {'RMSE H':>7s}")
    for s in range(S):
        row(wc.SECTORS[s], n[s], truth[s], err[rw][s], err[hw][s], sq[rw][s], sq[hw][s])
    row("all", n.sum(), truth.sum(), err[rw].sum(), err[hw].sum(), sq[rw].sum(), sq[hw].sum())

    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    pos = np.arange(S)
    for off, lab in ((-0.2, rw), (0.2, hw)):
        ax.bar(pos + off, err[lab] / n, width=0.36, color=COLOUR[lab], label=lab)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(pos, [f"{s}\n{c / n.sum():.0%}" for s, c in zip(wc.SECTORS, n)])
    ax.set(xlabel="CERRA wind from (share of cases)", ylabel="ws100 bias against CERRA (m/s)",
           title=f"{FARM} midpoint cell, test year, leads +{wc.ALL_LEADS[0]}..+{wc.ALL_LEADS[-1]} h")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1))
    out = HERE / "norther_bias.png"
    fig.savefig(out, dpi=150)
    print(f"\nsaved {out.relative_to(ROOT)}")


def main():
    k = paths.locations()
    z = zarr.open(str(k["cerra_power"]), mode="r")
    names = list(z.attrs["variables"])
    dates = pd.DatetimeIndex(z["dates"][:])
    lat, lon = np.asarray(z["latitudes"][:], float), wc.to_180(z["longitudes"][:])
    farms, cells, G = pw.farm_cells(lat, lon, REGION)
    W = G / G.sum(1, keepdims=True)
    f = farms.farm.tolist().index(FARM)

    mid = composition(z, names, lat, lon, farms, cells, G, f)
    timeseries(z, names, dates, lat, lon, farms, cells, W, f, mid, k)
    bias_by_direction(z, names, dates, lat, lon, mid)


if __name__ == "__main__":
    main()
