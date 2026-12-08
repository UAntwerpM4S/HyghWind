#!/usr/bin/env python3
"""HyghWind minus RegularWeather 100 m wind, by CERRA wind direction and speed at the BE farms (Figs. 9a, 10).

    python verification/wakecase.py ALL       # per wind direction: maps around the farms (Fig. 10)
    python verification/wakecase.py SPEED     # per wind direction and speed at the farm cells (Fig. 9b)

Every test-year forecast of both runs, at every lead in LEADS, is one case, sorted by the CERRA wind
at its valid time, averaged over the 15 BE farm cells: the direction it blows FROM, one of eight 45-deg
sectors, from u and v at 1000 hPa; the speed from ws100. Cases overlap (one init gives 12 leads).

ALL: per sector, the mean HyghWind - RegularWeather ws100 in every cell of BOX, also as a percentage
of RegularWeather's mean ws100 in that cell and sector, because the typical wind speed differs per
direction. The farm-cell value is a ratio of the farm-cell means. Saves the maps as
wakecase_ALL_sectors_percent.png and, with SAVE_DATA, data/wakecase_<run>_<ref>_sectors.csv (+ _turbines.csv).

SPEED: the farm-cell mean difference per sector and 1 m/s bin of the farm-mean CERRA ws100
(SPEED_EDGES), and over all directions. If the power loss pulls the wind (push ~ P'(u)), the
difference vanishes below cut-in and above rated. Saves wakecase_speed.png and
data/wakecase_<run>_<ref>_speed.csv; bins with fewer than SPEED_MIN_N cases are left blank.
"""

import sys
from multiprocessing import Pool
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
import zarr
from scipy.spatial import cKDTree

RUNS = {"RegularWeather": "RegularWeather", "HyghWind": "HyghWind"}   # label -> training run, reference first
LEADS = list(range(3, 37, 3))
BOX = (2.2, 4.0, 51.0, 52.2)                           # lon min, lon max, lat min, lat max of the ALL maps
DIFF_LIM = None                                        # ALL: colour limit (%); None = 99th percentile
SAVE_DATA = True                                       # also write the numbers as CSV to verification/data/
N_WORKERS = 8
SPEED_EDGES = list(range(0, 21)) + [np.inf]            # SPEED: m/s bins of farm-mean CERRA ws100
SPEED_MIN_N = 100                                      # SPEED: fewer cases -> blank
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
    """Sector index of the direction the wind blows FROM (meteorological, N = 337.5-22.5 deg)."""
    frm = (np.degrees(np.arctan2(-u, -v)) + 360.0) % 360.0
    return ((frm + 22.5) // 45).astype(int) % len(SECTORS)


def read_ws100(job):
    path, init, t2f = job
    with xr.open_dataset(path) as ds:
        return init, pd.DatetimeIndex(ds.time.values), ds["ws100"].values[:, t2f].astype(np.float64)


def test_cases(z, names, dates, lon, lat, be, box):
    """Test-year forecasts common to RUNS, farm-mean CERRA (u_1000, v_1000, ws100) per date, grid map."""
    found = {}
    for label, run in RUNS.items():
        epochs = forecast.finetune_checkpoints(run)
        found[label] = {p.name: p for p in forecast.output_dir(epochs[max(epochs)], "test").glob("forecast_*.nc")}
    common = sorted(set.intersection(*(set(f) for f in found.values())))
    inits = [pd.to_datetime(n[9:23], format="%Y%m%d%H%M%S") for n in common]
    print(f"{len(common)} test-year inits common to {', '.join(RUNS)}; leads {LEADS[0]}..{LEADS[-1]} h")

    a = dates.get_loc(inits[0])
    b = min(dates.searchsorted(inits[-1] + pd.Timedelta(hours=max(LEADS))) + 1, len(dates))
    x = z["data"].get_orthogonal_selection(
        (slice(a, b), [names.index(v) for v in ("u_1000", "v_1000", "ws100")], 0, be)).mean(-1)
    d2i = {d: i for i, d in enumerate(dates[a:b])}

    with xr.open_dataset(found[list(RUNS)[0]][common[0]]) as ds:
        flat, flon = np.asarray(ds.latitude.values, float), to_180(ds.longitude.values)
    _, t2f = cKDTree(np.c_[flon, flat]).query(np.c_[lon[box], lat[box]], k=1)
    return found, common, inits, x, d2i, t2f


def iter_cases(label, found, common, inits, d2i, t2f):
    """(index into x of the valid time, ws100 on the box) for every finite case at the LEADS."""
    jobs = [(found[label][n], t, t2f) for n, t in zip(common, inits)]
    with Pool(N_WORKERS) as pool:
        for k_, (init, times, ws) in enumerate(pool.imap(read_ws100, jobs, chunksize=8)):
            for j, vt in enumerate(times):
                if (vt - init) / pd.Timedelta(hours=1) in LEADS and vt in d2i and np.isfinite(ws[j]).all():
                    yield d2i[vt], ws[j]
            if (k_ + 1) % 500 == 0:
                print(f"  {label}: {k_ + 1}/{len(jobs)} forecasts", flush=True)


def tag():
    rw, hw = list(RUNS)
    return f"{RUNS[hw]}_{RUNS[rw]}"


def speed_bins(z, names, dates, lon, lat, be, box, in_box):
    found, common, inits, x, d2i, t2f = test_cases(z, names, dates, lon, lat, be, box)
    sec = sector_of(x[:, 0], x[:, 1])
    edges = np.asarray(SPEED_EDGES, float)
    spd = np.digitize(x[:, 2], edges) - 1
    S, B = len(SECTORS), len(edges) - 1

    farm = {lab: np.zeros((S, B)) for lab in RUNS}
    cnt = {lab: np.zeros((S, B)) for lab in RUNS}
    for label in RUNS:
        for i, ws in iter_cases(label, found, common, inits, d2i, t2f):
            if 0 <= spd[i] < B:
                farm[label][sec[i], spd[i]] += ws[in_box].mean()
                cnt[label][sec[i], spd[i]] += 1
    rw, hw = list(RUNS)
    assert np.array_equal(cnt[rw], cnt[hw]), "unpaired cases"
    n = cnt[rw]
    nb = n.sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        d_sb = (farm[hw] - farm[rw]) / n
        d_b = (farm[hw] - farm[rw]).sum(0) / nb

    lab = [f"{lo:g}-{hi:g}" if np.isfinite(hi) else f"{lo:g}+" for lo, hi in zip(edges[:-1], edges[1:])]
    print(f"\n{hw} - {rw}, ws100 (m/s) at the BE farm cells by farm-mean CERRA ws100; blank below {SPEED_MIN_N} cases")
    print(f"{'ws100':>7s} {'cases':>7s} {'all':>7s} " + " ".join(f"{s:>6s}" for s in SECTORS))
    rows = []
    for b in range(B):
        if nb[b] == 0:
            continue
        cells = " ".join(f"{d_sb[s, b]:6.2f}" if n[s, b] >= SPEED_MIN_N else f"{'':6s}" for s in range(S))
        print(f"{lab[b]:>7s} {int(nb[b]):7d} {d_b[b]:7.3f} {cells}")
        rows.append({"ws_lo": edges[b], "ws_hi": edges[b + 1], "sector": "all", "cases": int(nb[b]), "d_farms": d_b[b]})
        rows += [{"ws_lo": edges[b], "ws_hi": edges[b + 1], "sector": SECTORS[s], "cases": int(n[s, b]),
                  "d_farms": d_sb[s, b]} for s in range(S) if n[s, b]]
    if SAVE_DATA:
        data = HERE / "data"
        data.mkdir(exist_ok=True)
        pd.DataFrame(rows).to_csv(data / f"wakecase_{tag()}_speed.csv", index=False, float_format="%.4f")
        print(f"\nsaved data/wakecase_{tag()}_speed.csv")

    mid = np.where(np.isfinite(edges[1:]), (edges[:-1] + edges[1:]) / 2, edges[-2] + 0.5)
    ok = nb >= SPEED_MIN_N
    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    ax.bar(mid[ok], d_b[ok], 0.8, color="0.3")
    ax.axhline(0, c="k", lw=0.6)
    ax.set(xlabel="farm-mean CERRA ws100 (m/s)", ylabel=f"ws100, {hw} $-$ {rw} (m/s)",
           title=f"BE farm cells, all directions, test year, leads +{LEADS[0]}..+{LEADS[-1]} h ({int(nb.sum())} cases)")
    out = HERE / "wakecase_speed.png"
    fig.savefig(out, dpi=150)
    print(f"saved {out.relative_to(ROOT)}")


def all_sectors(z, names, dates, lon, lat, be, be_t, box, in_box, coslat):
    found, common, inits, x, d2i, t2f = test_cases(z, names, dates, lon, lat, be, box)
    sec = sector_of(x[:, 0], x[:, 1])

    S = len(SECTORS)
    sums = {lab: np.zeros((S, box.size)) for lab in RUNS}
    cnt = {lab: np.zeros(S) for lab in RUNS}
    for label in RUNS:
        for i, ws in iter_cases(label, found, common, inits, d2i, t2f):
            sums[label][sec[i]] += ws
            cnt[label][sec[i]] += 1
    rw, hw = list(RUNS)
    assert np.array_equal(cnt[rw], cnt[hw]), "unpaired cases"
    n = cnt[rw]
    diff = sums[hw] / n[:, None] - sums[rw] / n[:, None]
    dall = sums[hw].sum(0) / n.sum() - sums[rw].sum(0) / n.sum()
    base = sums[rw] / n[:, None]
    ball = sums[rw].sum(0) / n.sum()

    print(f"\n{hw} - {rw}, ws100 by CERRA wind direction at the BE farms")
    print(f"{'from':>5s} {'cases':>7s} {'share':>6s} {rw + ' farms':>21s} {'farms m/s':>10s} {'box m/s':>8s} {'farms %':>8s} {'box %':>6s}")
    for s in range(S):
        print(f"{SECTORS[s]:>5s} {int(n[s]):7d} {n[s] / n.sum():6.1%} {base[s, in_box].mean():21.2f} "
              f"{diff[s, in_box].mean():10.3f} {diff[s].mean():8.3f} "
              f"{100 * diff[s, in_box].mean() / base[s, in_box].mean():8.2f} {100 * diff[s].mean() / base[s].mean():6.2f}")
    print(f"{'all':>5s} {int(n.sum()):7d} {'':6s} {ball[in_box].mean():21.2f} {dall[in_box].mean():10.3f} {dall.mean():8.3f} "
          f"{100 * dall[in_box].mean() / ball[in_box].mean():8.2f} {100 * dall.mean() / ball.mean():6.2f}")

    if SAVE_DATA:
        data = HERE / "data"
        data.mkdir(exist_ok=True)
        pd.concat([pd.DataFrame({"sector": nm, "n": int(c), "lon": lon[box], "lat": lat[box],
                                 "farm": np.where(np.isin(box, be), "BE farm", ""),
                                 "ws_ref": b, "d_ws": d, "d_pct": 100 * d / b})
                   for nm, c, b, d in [*zip(SECTORS, n, base, diff), ("all", n.sum(), ball, dall)]]
                  ).to_csv(data / f"wakecase_{tag()}_sectors.csv", index=False, float_format="%.4f")
        be_t[["longitude", "latitude"]].to_csv(data / f"wakecase_{tag()}_turbines.csv", index=False, float_format="%.5f")
        print(f"\nsaved data/wakecase_{tag()}_sectors.csv and _turbines.csv")

    def farms(s=None):
        d, b = (dall, ball) if s is None else (diff[s], base[s])
        return f"{100 * d[in_box].mean() / b[in_box].mean():+.1f} %"

    mapped, mapped_all = 100 * diff / base, 100 * dall / ball
    lim = DIFF_LIM or np.nanpercentile(np.abs(mapped), 99)
    layout = [["NW", "N", "NE"], ["W", "all", "E"], ["SW", "S", "SE"]]
    fig, axs = plt.subplots(3, 3, figsize=(11, 11), layout="constrained")
    for r, row in enumerate(layout):
        for c, nm in enumerate(row):
            ax = axs[r, c]
            vals = mapped_all if nm == "all" else mapped[SECTORS.index(nm)]
            im = ax.tricontourf(lon[box], lat[box], vals, levels=np.linspace(-lim, lim, 21), cmap="RdBu_r", extend="both")
            ax.scatter(be_t.longitude, be_t.latitude, s=1, c="k", lw=0)
            ax.scatter(lon[be], lat[be], s=30, marker="s", facecolors="none", edgecolors="k", lw=0.5)
            ax.set(xlim=BOX[:2], ylim=BOX[2:], aspect=1 / coslat)
            if nm == "all":
                ax.set_title(f"all directions ({int(n.sum())} cases); farms {farms()}", fontsize=9)
            else:
                s = SECTORS.index(nm)
                ax.set_title(f"from {nm} ({int(n[s])} cases, {n[s] / n.sum():.0%}); farms {farms(s)}", fontsize=9)
                to = np.radians(45 * s + 180)                  # direction the wind blows to
                ax.annotate("", xy=(0.88 + 0.08 * np.sin(to), 0.88 + 0.08 * np.cos(to)),
                            xytext=(0.88 - 0.08 * np.sin(to), 0.88 - 0.08 * np.cos(to)),
                            xycoords="axes fraction", arrowprops=dict(arrowstyle="->", lw=1.5))
    fig.colorbar(im, ax=axs, shrink=0.6, label=f"ws100, {hw} $-$ {rw} (% of {rw} mean)")
    fig.suptitle(f"Test year, leads +{LEADS[0]}..+{LEADS[-1]} h, by CERRA wind direction at the BE farms")
    out = HERE / "wakecase_ALL_sectors_percent.png"
    fig.savefig(out, dpi=150)
    print(f"saved {out.relative_to(ROOT)}")


def main():
    if len(sys.argv) != 2 or sys.argv[1].upper() not in ("ALL", "SPEED"):
        raise SystemExit(__doc__)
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

    if sys.argv[1].upper() == "ALL":
        all_sectors(z, names, dates, lon, lat, be, be_t, box, in_box, coslat)
    else:
        speed_bins(z, names, dates, lon, lat, be, box, in_box)


if __name__ == "__main__":
    main()
