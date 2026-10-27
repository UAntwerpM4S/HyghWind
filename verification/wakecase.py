#!/usr/bin/env python3
"""Wake maps as in Van den Bleeken et al. (2025, Fig. 3): does HyghWind slow the wind behind the BE farms?

    python verification/wakecase.py                          # SECTOR / N_CASES below
    python verification/wakecase.py SE 20                    # 20 cases with CERRA wind from SE at the farms
    python verification/wakecase.py "2022-02-17 00:00" 24    # one init (and lead), e.g. the paper's case
    python verification/wakecase.py ALL                      # 8 sector maps over the whole test year

ALL: every test-year forecast of both runs, every lead in ALL_LEADS, is put in the sector of the
farm-mean CERRA 1000 hPa wind at its valid time (with farm-mean CERRA ws100 in ALL_WS_RANGE); the
eight panels show the mean HyghWind - RegularWeather ws100 per sector, the centre panel all
directions, all on one colour scale. The arrow shows where the wind blows to.

Two modes. With a sector, N cases are drawn from PERIOD whose valid time (init + LEAD) has the CERRA
1000 hPa wind at the BE farm cells (mean over the cells) from that 45-degree sector and with a
farm-mean CERRA ws100 in WS_RANGE; drawn at random (SEED), at least MIN_GAP_H apart. With a date,
only that init. The maps show the MEAN over the cases at the valid time: each run, HyghWind -
RegularWeather, and CERRA. A single case is dominated by run-to-run noise of a few tenths of m/s;
averaging cases from one sector keeps what points the same way every time. A wake is blue
downstream, i.e. away from the compass direction of the sector.

Test-year inits reuse inference/<run>/test/<epoch>/ when that forecast exists; others are run with
the final fine-tune checkpoint into verification/wakecase/ (about a minute per forecast, skipped
when present). Prints every case's farm-mean difference. Saves verification/wakecase_<tag>.png.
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
import zarr
from scipy.spatial import cKDTree

SECTOR = "SE"                                          # wind FROM, one of SECTORS; "ALL" = 8 sector maps; None = INIT
N_CASES = 20
INIT = "2022-02-17 00:00"                              # used when SECTOR is None
LEAD = 24                                              # h, a multiple of 3 up to 36
WS_RANGE = (6.0, 10.0)                                 # m/s, farm-mean CERRA ws100 at the valid time
PERIOD = ("2024-08-01 00:00", "2025-07-30 12:00")      # inits drawn from here (test year: forecasts exist)
MIN_GAP_H = 48                                         # drawn inits at least this far apart
SEED = 0
RUNS = {"RegularWeather": "RegularWeather", "HyghWind": "Wx25CF300NoForcing"}   # label -> training run
VARS = ["ws100", "ws10"]
BOX = (2.2, 4.0, 51.0, 52.2)                           # lon min, lon max, lat min, lat max
DIFF_LIM = None                                        # m/s colour limit of the difference; None = auto
GPU = 0
ALL_LEADS = list(range(3, 37, 3))                      # ALL: leads pooled
ALL_WS_RANGE = (0.0, np.inf)                           # ALL: farm-mean CERRA ws100 filter, e.g. (6, 10)
N_WORKERS = 8

SECTORS = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "inference"))
import forecast  # noqa: E402
import paths  # noqa: E402


def to_180(lon):
    return (np.asarray(lon, float) + 180.0) % 360.0 - 180.0


def sector_of(u, v):
    frm = (np.degrees(np.arctan2(-u, -v)) + 360.0) % 360.0
    return ((frm + 22.5) // 45).astype(int) % len(SECTORS), frm


def draw(z, names, dates, be, sector, n):
    a, b = dates.searchsorted(pd.Timestamp(PERIOD[0])), dates.searchsorted(pd.Timestamp(PERIOD[1]), "right")
    b = min(b + LEAD // 3, len(dates))
    x = z["data"].get_orthogonal_selection(
        (slice(a, b), [names.index(v) for v in ("u_1000", "v_1000", "ws100")], 0, be)).mean(-1)
    s, frm = sector_of(x[:, 0], x[:, 1])
    vts = dates[a:b]
    ok = (s == SECTORS.index(sector)) & (x[:, 2] >= WS_RANGE[0]) & (x[:, 2] < WS_RANGE[1])
    inits = vts[ok] - pd.Timedelta(hours=LEAD)
    inits = inits[(inits >= pd.Timestamp(PERIOD[0])) & (inits <= pd.Timestamp(PERIOD[1]))]
    print(f"{len(inits)} inits in {PERIOD[0][:10]} .. {PERIOD[1][:10]} with CERRA wind at the farms from "
          f"{sector} and ws100 in [{WS_RANGE[0]:g}, {WS_RANGE[1]:g}) m/s at +{LEAD} h")
    picked = []
    for t in np.random.default_rng(SEED).permutation(inits.to_numpy()):
        t = pd.Timestamp(t)
        if all(abs(t - p) >= pd.Timedelta(hours=MIN_GAP_H) for p in picked):
            picked.append(t)
        if len(picked) == n:
            break
    if len(picked) < n:
        print(f"only {len(picked)} inits at least {MIN_GAP_H} h apart")
    return sorted(picked)


def forecast_file(run, ckpt, init, tmp, k):
    test = forecast.output_dir(ckpt, "test") / f"forecast_{init:%Y%m%d%H%M%S}.nc"
    if test.exists():
        return test
    out = HERE / "wakecase" / f"{run}_{init:%Y%m%d%H}.nc"
    if not out.exists():
        out.parent.mkdir(exist_ok=True)
        print(f"  {run}: forecasting {init:%Y-%m-%d %H} ...", flush=True)
        ok, err = forecast.one_forecast(ckpt, init, out, GPU, tmp, k)
        if not ok:
            raise SystemExit(f"{run} {init}: forecast failed\n{err[-3000:]}")
    return out


def read_ws100(job):
    path, init, t2f = job
    with xr.open_dataset(path) as ds:
        return init, pd.DatetimeIndex(ds.time.values), ds["ws100"].values[:, t2f].astype(np.float64)


def all_sectors(z, names, dates, lon, lat, be, be_t, box, in_box, coslat):
    ckpts = {}
    for label, run in RUNS.items():
        epochs = forecast.finetune_checkpoints(run)
        ckpts[label] = epochs[max(epochs)]
    found = {lab: {p.name: p for p in forecast.output_dir(c, "test").glob("forecast_*.nc")} for lab, c in ckpts.items()}
    common = sorted(set.intersection(*(set(f) for f in found.values())))
    inits = [pd.to_datetime(n[9:23], format="%Y%m%d%H%M%S") for n in common]
    print(f"{len(common)} test-year inits common to {', '.join(RUNS)}; leads {ALL_LEADS[0]}..{ALL_LEADS[-1]} h")

    a = dates.get_loc(inits[0])
    b = min(dates.searchsorted(inits[-1] + pd.Timedelta(hours=max(ALL_LEADS))) + 1, len(dates))
    x = z["data"].get_orthogonal_selection(
        (slice(a, b), [names.index(v) for v in ("u_1000", "v_1000", "ws100")], 0, be)).mean(-1)
    sec, _ = sector_of(x[:, 0], x[:, 1])
    use = (x[:, 2] >= ALL_WS_RANGE[0]) & (x[:, 2] < ALL_WS_RANGE[1])
    d2i = {d: i for i, d in enumerate(dates[a:b])}

    with xr.open_dataset(found[list(RUNS)[0]][common[0]]) as ds:
        flat, flon = np.asarray(ds.latitude.values, float), to_180(ds.longitude.values)
    _, t2f = cKDTree(np.c_[flon, flat]).query(np.c_[lon[box], lat[box]], k=1)

    S = len(SECTORS)
    sums = {lab: np.zeros((S, box.size)) for lab in RUNS}
    cnt = {lab: np.zeros(S) for lab in RUNS}
    from multiprocessing import Pool
    for label in RUNS:
        jobs = [(found[label][n], t, t2f) for n, t in zip(common, inits)]
        with Pool(N_WORKERS) as pool:
            for k_, (init, times, ws) in enumerate(pool.imap(read_ws100, jobs, chunksize=8)):
                for j, vt in enumerate(times):
                    if (vt - init) / pd.Timedelta(hours=1) not in ALL_LEADS or vt not in d2i:
                        continue
                    i = d2i[vt]
                    if use[i] and np.isfinite(ws[j]).all():
                        sums[label][sec[i]] += ws[j]
                        cnt[label][sec[i]] += 1
                if (k_ + 1) % 500 == 0:
                    print(f"  {label}: {k_ + 1}/{len(jobs)} forecasts", flush=True)
    rw, hw = list(RUNS)
    assert np.array_equal(cnt[rw], cnt[hw]), "unpaired cases"
    n = cnt[rw]
    diff = sums[hw] / n[:, None] - sums[rw] / n[:, None]
    dall = sums[hw].sum(0) / n.sum() - sums[rw].sum(0) / n.sum()

    print(f"\n{hw} - {rw}, ws100 (m/s), farm-mean CERRA ws100 in [{ALL_WS_RANGE[0]:g}, {ALL_WS_RANGE[1]:g})")
    print(f"{'from':>5s} {'cases':>7s} {'share':>6s} {'farm cells':>11s} {'whole box':>10s}")
    for s in range(S):
        print(f"{SECTORS[s]:>5s} {int(n[s]):7d} {n[s] / n.sum():6.1%} {diff[s, in_box].mean():11.3f} {diff[s].mean():10.3f}")
    print(f"{'all':>5s} {int(n.sum()):7d} {'':6s} {dall[in_box].mean():11.3f} {dall.mean():10.3f}")

    lim = DIFF_LIM or np.nanpercentile(np.abs(diff), 99)
    layout = [["NW", "N", "NE"], ["W", "all", "E"], ["SW", "S", "SE"]]
    fig, axs = plt.subplots(3, 3, figsize=(11, 11), layout="constrained")
    for r, row in enumerate(layout):
        for c, nm in enumerate(row):
            ax = axs[r, c]
            vals = dall if nm == "all" else diff[SECTORS.index(nm)]
            im = ax.tricontourf(lon[box], lat[box], vals, levels=np.linspace(-lim, lim, 21), cmap="RdBu_r", extend="both")
            ax.scatter(be_t.longitude, be_t.latitude, s=1, c="k", lw=0)
            ax.scatter(lon[be], lat[be], s=30, marker="s", facecolors="none", edgecolors="k", lw=0.5)
            ax.set(xlim=BOX[:2], ylim=BOX[2:], aspect=1 / coslat)
            if nm == "all":
                ax.set_title(f"all directions ({int(n.sum())} cases); farms {vals[in_box].mean():+.2f}", fontsize=9)
            else:
                s = SECTORS.index(nm)
                ax.set_title(f"from {nm} ({int(n[s])} cases, {n[s] / n.sum():.0%}); farms {vals[in_box].mean():+.2f}",
                             fontsize=9)
                to = np.radians(45 * s + 180)                  # direction the wind blows to
                ax.annotate("", xy=(0.88 + 0.08 * np.sin(to), 0.88 + 0.08 * np.cos(to)),
                            xytext=(0.88 - 0.08 * np.sin(to), 0.88 - 0.08 * np.cos(to)),
                            xycoords="axes fraction", arrowprops=dict(arrowstyle="->", lw=1.5))
    fig.colorbar(im, ax=axs, shrink=0.6, label=f"ws100, {hw} $-$ {rw} (m/s)")
    fig.suptitle(f"Test year, leads +{ALL_LEADS[0]}..+{ALL_LEADS[-1]} h, by CERRA wind direction at the BE farms")
    out = HERE / "wakecase_ALL_sectors.png"
    fig.savefig(out, dpi=150)
    print(f"\nsaved {out.relative_to(ROOT)}")


def main():
    arg = sys.argv[1] if len(sys.argv) > 1 else (SECTOR or INIT)
    k = paths.locations()
    z = zarr.open(str(k["cerra_power"]), mode="r")
    names = list(z.attrs["variables"])
    dates = pd.DatetimeIndex(z["dates"][:])
    lat, lon = np.asarray(z["latitudes"][:], float), to_180(z["longitudes"][:])

    tt = pd.read_csv(ROOT / "data" / "power" / "turbines.csv")
    be_t = tt[tt.region == "BE"]
    coslat = np.cos(np.radians(lat.mean()))
    _, tc = cKDTree(np.c_[lon * coslat, lat]).query(np.c_[to_180(be_t.longitude) * coslat, be_t.latitude], k=1)
    be = np.unique(tc)
    box = np.nonzero((lon >= BOX[0]) & (lon <= BOX[1]) & (lat >= BOX[2]) & (lat <= BOX[3]))[0]
    in_box = np.searchsorted(box, be)                       # farm cells within the box arrays

    if arg.upper() == "ALL":
        return all_sectors(z, names, dates, lon, lat, be, be_t, box, in_box, coslat)
    if arg in SECTORS:
        n = int(sys.argv[2]) if len(sys.argv) > 2 else N_CASES
        inits = draw(z, names, dates, be, arg, n)
        tag = f"{arg}_{len(inits)}cases_{LEAD}h"
        what = (f"{len(inits)} cases, CERRA wind at the farms from {arg}, ws100 "
                f"{WS_RANGE[0]:g}-{WS_RANGE[1]:g} m/s, +{LEAD} h")
    else:
        lead = int(sys.argv[2]) if len(sys.argv) > 2 else LEAD
        globals()["LEAD"] = lead
        inits = [pd.Timestamp(arg)]
        tag = f"{inits[0]:%Y%m%d%H}_{lead}h"
        what = f"init {inits[0]:%Y-%m-%d %H} UTC, +{lead} h"
    if not inits:
        raise SystemExit("no cases")

    ckpts = {}
    for label, run in RUNS.items():
        epochs = forecast.finetune_checkpoints(run)
        ckpts[label] = epochs[max(epochs)]                 # final epoch, as for the paper
        forecast.prepare(ckpts[label])

    vidx = [names.index(v) for v in VARS + ["u_1000", "v_1000"]]
    sums = {lab: np.zeros((len(VARS), box.size)) for lab in [*RUNS, "CERRA"]}
    t2f, rows = None, []
    rw, hw = list(RUNS)
    with tempfile.TemporaryDirectory(prefix="wakecase_") as tmp:
        for init in inits:
            vt = init + pd.Timedelta(hours=LEAD)
            cerra = z["data"].get_orthogonal_selection((dates.get_loc(vt), vidx, 0, box))
            sums["CERRA"] += cerra[:len(VARS)]
            case = {}
            for label, run in RUNS.items():
                f = forecast_file(run, ckpts[label], init, tmp, k)
                with xr.open_dataset(f) as ds:
                    if t2f is None:
                        flat, flon = np.asarray(ds.latitude.values, float), to_180(ds.longitude.values)
                        _, t2f = cKDTree(np.c_[flon, flat]).query(np.c_[lon[box], lat[box]], k=1)
                    j = {pd.Timestamp(t): i for i, t in enumerate(ds.time.values)}[vt]
                    case[label] = np.stack([ds[v].values[j, t2f] for v in VARS])
                sums[label] += case[label]
            u, v = cerra[len(VARS), in_box].mean(), cerra[len(VARS) + 1, in_box].mean()
            rows.append({"init": f"{init:%Y-%m-%d %H}", "from_deg": sector_of(np.array(u), np.array(v))[1].item(),
                         "cerra_ws100": cerra[VARS.index("ws100"), in_box].mean() if "ws100" in VARS else np.nan,
                         **{f"d_{var}": (case[hw][i] - case[rw][i])[in_box].mean() for i, var in enumerate(VARS)}})

    df = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print(f"\n{what}: farm-cell mean per case ({hw} - {rw}, m/s)")
    print(df.round(2).to_string(index=False))
    print("mean: " + "  ".join(f"{c} {df[c].mean():+.3f} (se {df[c].std() / np.sqrt(len(df)):.3f}, "
                                f"{(df[c] < 0).mean():.0%} negative)" for c in df if c.startswith("d_")))

    mean = {lab: s / len(inits) for lab, s in sums.items()}
    cols = [rw, hw, f"{hw} $-$ {rw}", "CERRA"]
    lon_b, lat_b = lon[box], lat[box]
    fig, axs = plt.subplots(len(VARS), len(cols), figsize=(3.6 * len(cols), 3.3 * len(VARS)),
                            layout="constrained", squeeze=False)
    for r, var in enumerate(VARS):
        vals = [mean[rw][r], mean[hw][r], mean[hw][r] - mean[rw][r], mean["CERRA"][r]]
        lo = min(x.min() for x in (vals[0], vals[1], vals[3]))
        hi = max(x.max() for x in (vals[0], vals[1], vals[3]))
        dl = DIFF_LIM or np.abs(vals[2]).max()
        for c, (ax, x) in enumerate(zip(axs[r], vals)):
            diff = c == 2
            im = ax.tricontourf(lon_b, lat_b, x, levels=np.linspace(-dl, dl, 21) if diff else np.linspace(lo, hi, 21),
                                cmap="RdBu_r" if diff else "viridis", extend="both")
            ax.scatter(be_t.longitude, be_t.latitude, s=1, c="k", lw=0)
            ax.scatter(lon[be], lat[be], s=40, marker="s", facecolors="none", edgecolors="k" if diff else "w", lw=0.6)
            ax.set(xlim=BOX[:2], ylim=BOX[2:], aspect=1 / coslat)
            ax.set_title(f"{cols[c]}, {var}", fontsize=9)
            if c in (2, 3):
                fig.colorbar(im, ax=axs[r, c] if diff else axs[r, [0, 1, 3]].tolist(), shrink=0.8, label="m/s")
    fig.suptitle(("Mean over " if len(inits) > 1 else "") + what)
    out = HERE / f"wakecase_{tag}.png"
    fig.savefig(out, dpi=150)
    print(f"\nsaved {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
