#!/usr/bin/env python3
"""Wake maps as in Van den Bleeken et al. (2025, Fig. 3): does HyghWind slow the wind behind the BE farms?

    python verification/wakecase.py                          # SECTOR / N_CASES below
    python verification/wakecase.py SE 20                    # 20 cases with CERRA wind from SE at the farms
    python verification/wakecase.py "2022-02-17 00:00" 24    # one init (and lead), e.g. the paper's case
    python verification/wakecase.py ALL                      # 8 sector maps over the whole test year
    python verification/wakecase.py SPEED                    # the difference binned by CERRA wind speed

SPEED: the same test-year cases as ALL, binned by farm-mean CERRA ws100 (SPEED_EDGES) and sector. If
the power loss pulls the wind (push ~ P'(u)), the farm-cell difference vanishes below cut-in and above
rated; a bias that stays above rated is something else. A case is one (init, lead): they overlap.

ALL: every test-year forecast of both runs, every lead in ALL_LEADS, is put in the sector of the
farm-mean CERRA 1000 hPa wind at its valid time (with farm-mean CERRA ws100 in ALL_WS_RANGE); the
eight panels show the mean HyghWind - RegularWeather ws100 per sector, the centre panel all
directions, all on one colour scale. The arrow shows where the wind blows to. With ALL_PERCENT the
difference is a percentage of RegularWeather's mean ws100 for that cell and sector, because the
typical wind speed differs per direction; saved as wakecase_ALL_sectors_percent.png.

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

SECTOR = "SE"                                          # wind FROM, one of SECTORS; "ALL" = 8 sector maps; "SPEED"; None = INIT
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
DIFF_LIM = None                                        # colour limit of the difference (m/s, or % with ALL_PERCENT); None = auto
GPU = 0
ALL_LEADS = list(range(3, 37, 3))                      # ALL: leads pooled
ALL_WS_RANGE = (0.0, np.inf)                           # ALL: farm-mean CERRA ws100 filter, e.g. (6, 10)
ALL_PERCENT = True                                     # ALL: map the difference in % of the baseline mean; False = m/s
SAVE_DATA = True                                       # ALL: also write the maps as CSV to verification/data/
N_WORKERS = 8
SPEED_EDGES = list(range(0, 21)) + [np.inf]            # SPEED: m/s bins of farm-mean CERRA ws100
SPEED_MIN_N = 100                                      # SPEED: fewer cases -> not drawn, blank in the sector table

SECTORS = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
SECTOR_STYLE = {                                       # SPEED plot: Okabe-Ito colours (colour-blind safe) + distinct markers
    "N": ("#E69F00", "o"), "NE": ("#56B4E9", "s"), "E": ("#009E73", "^"), "SE": ("#D55E00", "v"),
    "S": ("#0072B2", "D"), "SW": ("#CC79A7", "P"), "W": ("#B8A200", "X"), "NW": ("#882255", "*"),
}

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


def test_cases(z, names, dates, lon, lat, be, box):
    """Test-year forecasts common to RUNS, farm-mean CERRA (u_1000, v_1000, ws100) per date, grid map."""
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
    d2i = {d: i for i, d in enumerate(dates[a:b])}

    with xr.open_dataset(found[list(RUNS)[0]][common[0]]) as ds:
        flat, flon = np.asarray(ds.latitude.values, float), to_180(ds.longitude.values)
    _, t2f = cKDTree(np.c_[flon, flat]).query(np.c_[lon[box], lat[box]], k=1)
    return found, common, inits, x, d2i, t2f


def iter_cases(label, found, common, inits, d2i, t2f):
    """(index into x of the valid time, ws100 on the box) for every finite case at the ALL_LEADS."""
    from multiprocessing import Pool
    jobs = [(found[label][n], t, t2f) for n, t in zip(common, inits)]
    with Pool(N_WORKERS) as pool:
        for k_, (init, times, ws) in enumerate(pool.imap(read_ws100, jobs, chunksize=8)):
            for j, vt in enumerate(times):
                if (vt - init) / pd.Timedelta(hours=1) in ALL_LEADS and vt in d2i and np.isfinite(ws[j]).all():
                    yield d2i[vt], ws[j]
            if (k_ + 1) % 500 == 0:
                print(f"  {label}: {k_ + 1}/{len(jobs)} forecasts", flush=True)


def speed_bins(z, names, dates, lon, lat, be, box, in_box):
    found, common, inits, x, d2i, t2f = test_cases(z, names, dates, lon, lat, be, box)
    sec, _ = sector_of(x[:, 0], x[:, 1])
    edges = np.asarray(SPEED_EDGES, float)
    spd = np.digitize(x[:, 2], edges) - 1
    S, B = len(SECTORS), len(edges) - 1

    farm = {lab: np.zeros((S, B)) for lab in RUNS}
    whole = {lab: np.zeros(B) for lab in RUNS}
    cnt = {lab: np.zeros((S, B)) for lab in RUNS}
    for label in RUNS:
        for i, ws in iter_cases(label, found, common, inits, d2i, t2f):
            if 0 <= spd[i] < B:
                farm[label][sec[i], spd[i]] += ws[in_box].mean()
                whole[label][spd[i]] += ws.mean()
                cnt[label][sec[i], spd[i]] += 1
    rw, hw = list(RUNS)
    assert np.array_equal(cnt[rw], cnt[hw]), "unpaired cases"
    n = cnt[rw]
    nb = n.sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        d_sb = (farm[hw] - farm[rw]) / n
        d_b = (farm[hw] - farm[rw]).sum(0) / nb
        d_box = (whole[hw] - whole[rw]) / nb

    lab = [f"{lo:g}-{hi:g}" if np.isfinite(hi) else f"{lo:g}+" for lo, hi in zip(edges[:-1], edges[1:])]
    print(f"\n{hw} - {rw}, ws100 (m/s) by farm-mean CERRA ws100 at the valid time; "
          f"sector columns = farm cells, blank below {SPEED_MIN_N} cases")
    print(f"{'ws100':>7s} {'cases':>7s} {'farms':>7s} {'box':>7s} " + " ".join(f"{s:>6s}" for s in SECTORS))
    rows = []
    for b in range(B):
        if nb[b] == 0:
            continue
        cells = " ".join(f"{d_sb[s, b]:6.2f}" if n[s, b] >= SPEED_MIN_N else f"{'':6s}" for s in range(S))
        print(f"{lab[b]:>7s} {int(nb[b]):7d} {d_b[b]:7.3f} {d_box[b]:7.3f} {cells}")
        rows.append({"ws_lo": edges[b], "ws_hi": edges[b + 1], "sector": "all", "cases": int(nb[b]),
                     "d_farms": d_b[b], "d_box": d_box[b]})
        rows += [{"ws_lo": edges[b], "ws_hi": edges[b + 1], "sector": SECTORS[s], "cases": int(n[s, b]),
                  "d_farms": d_sb[s, b], "d_box": np.nan} for s in range(S) if n[s, b]]
    pd.DataFrame(rows).to_csv(HERE / "wakecase_speed.csv", index=False)

    mid = np.where(np.isfinite(edges[1:]), (edges[:-1] + edges[1:]) / 2, edges[-2] + 0.5)
    ok = nb >= SPEED_MIN_N
    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    ax2 = ax.twinx()
    ax2.bar(mid, nb / nb.sum(), width=0.9, color="0.88")
    ax2.set_ylabel("share of cases")
    ax.set_zorder(ax2.get_zorder() + 1)
    ax.patch.set_visible(False)
    for s in range(S):                              # colour-blind safe: Okabe-Ito colours, plus a marker and an end label each
        m = n[s] >= SPEED_MIN_N
        c, mk = SECTOR_STYLE[SECTORS[s]]
        ax.plot(mid[m], d_sb[s, m], "-", c=c, marker=mk, ms=4, lw=1.2, label=f"farms, from {SECTORS[s]}")
        if m.any():
            ax.annotate(SECTORS[s], (mid[m][-1], d_sb[s, m][-1]), xytext=(4, 0), textcoords="offset points",
                        va="center", fontsize=7, color=c)
    ax.plot(mid[ok], d_b[ok], "o-k", lw=2, label="farms, all directions")
    ax.plot(mid[ok], d_box[ok], "s--", c="0.4", lw=1.5, label="whole box, all directions")
    ax.axhline(0, c="k", lw=0.6)
    ax.set(xlabel="farm-mean CERRA ws100 at the valid time (m/s)", ylabel=f"ws100, {hw} $-$ {rw} (m/s)",
           xticks=edges[:-1][::2])
    ax.legend(fontsize=7, ncol=2)
    ax.set_title(f"Test year, leads +{ALL_LEADS[0]}..+{ALL_LEADS[-1]} h ({int(nb.sum())} cases)", fontsize=10)
    out = HERE / "wakecase_speed.png"
    fig.savefig(out, dpi=150)
    print(f"\nsaved {out.relative_to(ROOT)}, {(HERE / 'wakecase_speed.csv').relative_to(ROOT)}")


def all_sectors(z, names, dates, lon, lat, be, be_t, box, in_box, coslat):
    found, common, inits, x, d2i, t2f = test_cases(z, names, dates, lon, lat, be, box)
    sec, _ = sector_of(x[:, 0], x[:, 1])
    use = (x[:, 2] >= ALL_WS_RANGE[0]) & (x[:, 2] < ALL_WS_RANGE[1])

    S = len(SECTORS)
    sums = {lab: np.zeros((S, box.size)) for lab in RUNS}
    cnt = {lab: np.zeros(S) for lab in RUNS}
    for label in RUNS:
        for i, ws in iter_cases(label, found, common, inits, d2i, t2f):
            if use[i]:
                sums[label][sec[i]] += ws
                cnt[label][sec[i]] += 1
    rw, hw = list(RUNS)
    assert np.array_equal(cnt[rw], cnt[hw]), "unpaired cases"
    n = cnt[rw]
    diff = sums[hw] / n[:, None] - sums[rw] / n[:, None]
    dall = sums[hw].sum(0) / n.sum() - sums[rw].sum(0) / n.sum()
    base = sums[rw] / n[:, None]
    ball = sums[rw].sum(0) / n.sum()

    print(f"\n{hw} - {rw}, ws100, farm-mean CERRA ws100 in [{ALL_WS_RANGE[0]:g}, {ALL_WS_RANGE[1]:g})")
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
        tag = f"{RUNS[hw]}_{RUNS[rw]}"
        pd.concat([pd.DataFrame({"sector": nm, "n": int(c), "lon": lon[box], "lat": lat[box],
                                 "farm": np.where(np.isin(box, be), "BE farm", ""),
                                 "ws_ref": b, "d_ws": d, "d_pct": 100 * d / b})
                   for nm, c, b, d in [*zip(SECTORS, n, base, diff), ("all", n.sum(), ball, dall)]]
                  ).to_csv(data / f"wakecase_{tag}_sectors.csv", index=False, float_format="%.4f")
        be_t[["longitude", "latitude"]].to_csv(data / f"wakecase_{tag}_turbines.csv", index=False, float_format="%.5f")
        print(f"\nsaved {(data / f'wakecase_{tag}_sectors.csv').relative_to(ROOT)} and _turbines.csv")

    def farms(s=None):
        d, b = (dall, ball) if s is None else (diff[s], base[s])
        return f"{100 * d[in_box].mean() / b[in_box].mean():+.1f} %" if ALL_PERCENT else f"{d[in_box].mean():+.2f}"

    mapped, mapped_all = (100 * diff / base, 100 * dall / ball) if ALL_PERCENT else (diff, dall)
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
    unit = f"% of {rw} mean" if ALL_PERCENT else "m/s"
    fig.colorbar(im, ax=axs, shrink=0.6, label=f"ws100, {hw} $-$ {rw} ({unit})")
    fig.suptitle(f"Test year, leads +{ALL_LEADS[0]}..+{ALL_LEADS[-1]} h, by CERRA wind direction at the BE farms")
    out = HERE / ("wakecase_ALL_sectors_percent.png" if ALL_PERCENT else "wakecase_ALL_sectors.png")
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
    if arg.upper() == "SPEED":
        return speed_bins(z, names, dates, lon, lat, be, box, in_box)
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
