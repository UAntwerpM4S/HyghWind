#!/usr/bin/env python3
"""Test-year power: the Belgian total from every method, on one paired sample, per lead.

    python verification/power.py

Methods (edit the settings below):
  direct       a run's own capacityfactor head, P = sum_cell cf x cell capacity
  curve        the farms' MEASURED power curves (IEC method of bins) on a run's forecast ws100
  powertransformer  the BE total from powertransformer/apply.py's output, one per variant

Observations are end-labelled: obs at t = mean over [t-3h, t). The curve is read at the
window-mean farm wind 1/2[ws(t-3h) + ws(t)], the convention it was measured in.

Measured curve: per farm, CERRA ws100 at the farm's cells (capacity-weighted, window-mean) against
observed farm power over CURVE_FIT, median of each 0.5 m/s bin with >= MIN_BIN cases,
interpolated between bin centres, 0 below the first bin, flat above the last.

A case counts only when every Belgian farm reports at every observation a method needs, and only
inits every method has are used -- one sample for all.

Regimes split the cases on the CERRA truth wind: ws100 at the farm cells, capacity-weighted, as
the window mean over [t-3h, t] (the observation's own window). Never on observed power -- binning on
the outcome selects on it. Prints MAE (% of capacity), RMSE and bias
(MW) per lead and pooled; saves verification/power_BE.png and power_BE_regimes.png.

SEASONS splits the same cases on the season of the valid time (DJF, MAM, JJA, SON): prints MAE and bias
per season, how much lower the direct head's MAE is than every other method's, and saves
verification/power_BE_seasons.png.

EXCLUDE drops farms from the total (e.g. ["Northwester2"], derated in the test year, see
availability.py). Cell methods keep cf x the remaining farms' capacity in each cell, the same
capacity-weighted split the target is built with.
"""

import re
import sys
from concurrent.futures import ThreadPoolExecutor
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

DIRECT = {"HyghWind": "Wx25CF300NoForcing"}
CURVE = {"Power curve (RegularWeather wind)": "RegularWeather",
         "Power curve (HyghWind wind)": "Wx25CF300NoForcing"}
PT_RUN = "RegularWeather-e019"           # forecasts the power transformer was applied to (benchmark)
PT_HYBRID = "Wx25CF300NoForcing-e019"    # ... and to HyghWind's wind (missing file = skipped)
CURVE_FIT = ("2020-01-01 00:00", "2024-01-31 21:00")
REGIMES = [0.0, 4.5, 8.0, 12.0, np.inf]          # m/s, truth fleet ws100
BIN_WIDTH = 0.5
MIN_BIN = 30
LEADS = list(range(3, 37, 3))
REGION = "BE"
PLOT_METRIC = "mae"                              # per-lead table and figures: "mae" or "rmse"
SEASONS = True                                   # also score per season of the valid time
SAVE_DATA = True                                 # write every plotted/printed table as CSV to verification/data/
EXCLUDE = []                                     # farm names as in farms.csv
N_WORKERS = 8

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
import paths  # noqa: E402

POWERTRANSFORMER = {"Transformer (RegularWeather wind)": f"powertransformer/output/{PT_RUN}-narrow.nc",
                    "Transformer (HyghWind wind)": f"powertransformer/output/{PT_HYBRID}-narrow.nc"}
STYLE = {                                # colour = method, line style = wind source (solid HyghWind, dashed RegularWeather)
    "HyghWind": ("tab:blue", "-", "D"),
    "Power curve (HyghWind wind)": ("black", "-", "x"),
    "Power curve (RegularWeather wind)": ("black", "--", "x"),
    "Transformer (HyghWind wind)": ("tab:red", "-", "^"),
    "Transformer (RegularWeather wind)": ("tab:red", "--", "^"),
}


def write_csv(df, name, **kw):
    """verification/data/<name>.csv when SAVE_DATA; returns nothing."""
    if not SAVE_DATA:
        return
    out = HERE / "data"
    out.mkdir(exist_ok=True)
    df.to_csv(out / f"{name}.csv", float_format="%.4f", **kw)
    print(f"saved data: {(out / name).relative_to(ROOT)}.csv")


def to_180(lon):
    return (np.asarray(lon, float) + 180.0) % 360.0 - 180.0


def init_of(p):
    return pd.to_datetime(re.search(r"(\d{14})", p.name).group(1), format="%Y%m%d%H%M%S")


def test_files(source):
    d = Path(source)
    if not d.is_dir():
        dirs = sorted((ROOT / "inference" / source / "test").glob("e*"))
        if len(dirs) != 1:
            raise SystemExit(f"{source}: expected one epoch folder, found {[x.name for x in dirs]}")
        d = dirs[0]
    return d, {init_of(p): p for p in d.glob("forecast_*.nc")}


def grid_map(path, lat, lon):
    with xr.open_dataset(path) as f:
        flat, flon = np.asarray(f.latitude.values, float), to_180(f.longitude.values)
    dist, idx = cKDTree(np.c_[flon, flat]).query(np.c_[lon, lat], k=1)
    if dist.max() > 1e-4:
        raise SystemExit(f"{path.parent}: farm cells not on its grid")
    return idx


def farm_cells(lat, lon, region):
    """(farms, cells, G): the region's farms, their grid cells, and G[farm, cell] = MW."""
    farms = pd.read_csv(ROOT / "data" / "power" / "farms.csv")
    farms = farms[farms.region == region].reset_index(drop=True)
    tt = pd.read_csv(ROOT / "data" / "power" / "turbines.csv")
    tt = tt[tt.farm.isin(farms.farm)]
    coslat = np.cos(np.radians(lat.mean()))
    _, tc = cKDTree(np.c_[lon * coslat, lat]).query(
        np.c_[to_180(tt.longitude) * coslat, tt.latitude.to_numpy()], k=1)
    cells = np.unique(tc)
    G = np.zeros((len(farms), cells.size))
    for (f, c), mw in tt.assign(cell=tc).groupby(["farm", "cell"]).capacity_mw.sum().items():
        G[farms.farm.tolist().index(f), np.searchsorted(cells, c)] = mw
    return farms, cells, G


def read_ws100(z, names, cells, a, b):
    k = names.index("ws100")

    def read(s):
        return s, z["data"].get_orthogonal_selection((slice(s, min(s + 512, b + 1)), k, 0, cells))

    ws = np.empty((b + 1 - a, cells.size), np.float32)
    with ThreadPoolExecutor(8) as pool:
        for s, block in pool.map(read, range(a, b + 1, 512)):
            ws[s - a:s - a + block.shape[0]] = block
    return ws


def fit_curves(z, names, dates, cells, W, obs, farms, window=CURVE_FIT):
    a, b = (dates.get_loc(pd.Timestamp(t)) for t in window)
    farm_ws = read_ws100(z, names, cells, a, b) @ W.T
    win = np.full_like(farm_ws, np.nan)
    win[1:] = 0.5 * (farm_ws[:-1] + farm_ws[1:])
    times = dates[a:b + 1]
    edges = np.arange(0, 30 + BIN_WIDTH, BIN_WIDTH)
    mid = 0.5 * (edges[:-1] + edges[1:])
    curves = []
    print(f"measured curves, {window[0][:10]} .. {window[1][:10]}, median of {BIN_WIDTH} m/s bins "
          f"with >= {MIN_BIN} cases")
    for i, f in enumerate(farms.farm):
        o = obs[f].reindex(times).to_numpy(float)
        m = np.isfinite(o) & np.isfinite(win[:, i])
        idx = np.digitize(win[m, i], edges) - 1
        val = np.array([np.median(o[m][idx == j]) if (idx == j).sum() >= MIN_BIN else np.nan
                        for j in range(mid.size)])
        use = np.isfinite(val)
        curves.append((mid[use], val[use]))
        cap = float(farms.capacity_mw.iloc[i])
        print(f"  {f:14s} {m.sum():6d} cases {use.sum():3d} bins {mid[use][0]:5.2f}-{mid[use][-1]:5.2f} m/s  "
              f"plateau {val[use].max() / cap * 100:5.1f}% of {cap:.1f} MW")
    return curves


def one_init(job):
    """MW per (lead, farm) for every method. Direct: cf x the farm's capacity in each cell."""
    init, sources = job
    out = {}
    for name, (kind, path, cells, extra) in sources.items():
        with xr.open_dataset(path) as f:
            pos = {pd.Timestamp(t): j for j, t in enumerate(f.time.values)}
            var = "ws100" if kind == "curve" else "capacityfactor"
            a = f[var].values[:, cells]
        n_farms = len(extra[1]) if kind == "curve" else extra.shape[0]
        mw = np.full((len(LEADS), n_farms), np.nan)
        for k, h in enumerate(LEADS):
            vt = init + pd.Timedelta(hours=h)
            j = pos.get(vt)
            if j is None:
                continue
            if kind == "curve":
                jp = pos.get(vt - pd.Timedelta(hours=3))
                if jp is None:
                    continue
                W, curves = extra
                ws = 0.5 * (a[jp] + a[j]) @ W.T
                mw[k] = [np.interp(ws[i], xs, ys, left=0.0, right=ys[-1]) for i, (xs, ys) in enumerate(curves)]
            else:
                mw[k] = extra @ a[j]                                  # G (farm, cell) @ cf (cell)
        out[name] = mw
    return init, out


def save_data(inits, pred, obs, ok, reg, labels, fleet_ws, methods, cap):
    """Every paired case, plus the per-lead and per-regime scores the figures show, as CSV."""
    out = HERE / "data"
    out.mkdir(exist_ok=True)
    N, L = obs.shape
    cases = pd.DataFrame({"init": np.repeat(pd.DatetimeIndex(inits), L), "lead_h": np.tile(LEADS, N)})
    cases["valid_time"] = cases.init + pd.to_timedelta(cases.lead_h, unit="h")
    cases["paired"] = ok.ravel()
    cases["obs_MW"] = obs.ravel()
    cases["fleet_ws100"] = fleet_ws.ravel()
    cases["regime"] = [labels[g] if 0 <= g < len(labels) else "" for g in reg.ravel()]
    for n in methods:
        cases[n] = pred[n].ravel()
    cases.to_csv(out / f"power_{REGION}_cases.csv", index=False, float_format="%.3f")

    def scores(mask_of):
        rows = []
        for n in methods:
            for k, h in enumerate(LEADS):
                for key, m in mask_of(k):
                    e = (pred[n][:, k] - obs[:, k])[m]
                    rows.append({**key, "lead_h": h, "method": n, "n": e.size,
                                 "mae_pct": np.abs(e).mean() / cap * 100, "rmse_pct": np.sqrt((e ** 2).mean()) / cap * 100,
                                 "bias_MW": e.mean()})
        return pd.DataFrame(rows)

    scores(lambda k: [({}, ok[:, k])]).to_csv(out / f"power_{REGION}_leads.csv", index=False, float_format="%.4f")
    scores(lambda k: [({"regime": lab}, ok[:, k] & (reg[:, k] == g)) for g, lab in enumerate(labels)]).to_csv(
        out / f"power_{REGION}_regimes.csv", index=False, float_format="%.4f")
    print(f"\nsaved data: {out.relative_to(ROOT)}/power_{REGION}_{{cases,leads,regimes}}.csv")


def style(n):
    color, ls, marker = STYLE.get(n, ("grey", "-", "o"))
    return dict(color=color, ls=ls, marker=marker, ms=5, mew=1.5, label=n)


def main():
    k = paths.locations()
    z = zarr.open(str(k["cerra_power"]), mode="r")
    names = list(z.attrs["variables"])
    dates = pd.DatetimeIndex(z["dates"][:])
    lat, lon = np.asarray(z["latitudes"][:], float), to_180(z["longitudes"][:])

    farms, cells, G = farm_cells(lat, lon, REGION)
    missing = set(EXCLUDE) - set(farms.farm)
    if missing:
        raise SystemExit(f"EXCLUDE: {sorted(missing)} not {REGION} farms")
    keep = ~farms.farm.isin(EXCLUDE).to_numpy()
    cap_cell, W = G[keep].sum(0), G / G.sum(1, keepdims=True)
    cap = float(farms.capacity_mw[keep].sum())
    print(f"{REGION}: {keep.sum()} farms, {cap:.1f} MW on {cells.size} cells"
          + (f"  (excluded: {', '.join(EXCLUDE)})" if EXCLUDE else "") + "\n")

    obs = pd.read_csv(ROOT / "data" / "power" / "power_obs.csv", index_col=0, parse_dates=True)
    obs.index = obs.index.tz_convert(None)
    total = obs[farms.farm[keep]].sum(axis=1, min_count=int(keep.sum()))
    curves = fit_curves(z, names, dates, cells, W, obs, farms) if CURVE else None

    methods = {}
    for name, run in DIRECT.items():
        d, files = test_files(run)
        methods[name] = ("direct", d, files, G)
    for name, run in CURVE.items():
        d, files = test_files(run)
        methods[name] = ("curve", d, files, (W, curves))
    tables = {}
    for name, rel in POWERTRANSFORMER.items():
        path = ROOT / rel
        if not path.exists():
            print(f"skipped {name}: no {rel}")
            continue
        with xr.open_dataset(path) as f:
            assert list(f.lead_time.values) == LEADS, f"{rel}: leads {list(f.lead_time.values)}"
            if not np.allclose(f.cap_cell.values, G.sum(0)):
                raise SystemExit(f"{rel}: cells differ from {REGION}'s farm cells")
            per_farm = f.cf_pred.values @ G.T                             # (init, lead, farm) MW
            tables[name] = pd.DataFrame(per_farm[..., keep].sum(-1), index=pd.DatetimeIndex(f.init.values))
    inits = sorted(set.intersection(*(set(m[2]) for m in methods.values()), *(set(t.index) for t in tables.values())))
    print()
    for name, (kind, d, files, _) in methods.items():
        print(f"{name:42s} {len(files):5d} forecasts  {d}")
    for name, tab in tables.items():
        print(f"{name:42s} {len(tab):5d} forecasts  {ROOT / POWERTRANSFORMER[name]}")
    print(f"{len(inits)} inits common to all methods\n")

    idx = {name: grid_map(next(iter(m[2].values())), lat[cells], lon[cells]) for name, m in methods.items()}
    jobs = [(t, {n: (m[0], m[2][t], idx[n], m[3]) for n, m in methods.items()}) for t in inits]
    with Pool(N_WORKERS) as pool:
        res = dict(pool.map(one_init, jobs, chunksize=8))

    N, L = len(inits), len(LEADS)
    pred = {n: np.stack([res[t][n] for t in inits])[..., keep].sum(-1) for n in methods}   # (init, lead) MW
    pred.update({n: tab.loc[inits].to_numpy(float) for n, tab in tables.items()})
    methods = {**methods, **{n: None for n in tables}}
    vt = np.array(inits, dtype="datetime64[ns]")[:, None] + (np.asarray(LEADS, "int64") * 3_600_000_000_000).astype("timedelta64[ns]")
    obs_vt = total.reindex(pd.DatetimeIndex(vt.ravel())).to_numpy().reshape(N, L)
    o = {n: obs_vt for n in methods}
    ok = np.logical_and.reduce([np.isfinite(pred[n]) & np.isfinite(obs_vt) for n in methods])
    print(f"paired cases: {ok.sum()} of {N * L} (init, lead)")

    err = {n: np.where(ok, pred[n] - o[n], np.nan) for n in methods}
    w = max(len(n) for n in methods)
    for title, sel in ((f"+{LEADS[0]}..+{LEADS[-1]} h", np.ones(len(LEADS), bool)),):   # all leads, as in the paper
        print(f"\n{REGION} total, {title}")
        print(f"  {'method':{w}s}  {'MAE %':>6s}  {'RMSE MW':>8s}  {'bias MW':>8s}  {'sd ratio':>8s}  {'r':>5s}")
        for n in methods:
            e = err[n][:, sel][ok[:, sel]]
            p, y = pred[n][:, sel][ok[:, sel]], o[n][:, sel][ok[:, sel]]
            print(f"  {n:{w}s}  {np.abs(e).mean() / cap * 100:6.2f}  {np.sqrt((e ** 2).mean()):8.1f}  "
                  f"{e.mean():+8.1f}  {p.std() / y.std():8.2f}  {np.corrcoef(p, y)[0, 1]:5.3f}")

    first = dates.get_loc(pd.Timestamp(inits[0]))
    last = min(dates.searchsorted(pd.Timestamp(inits[-1]) + pd.Timedelta(hours=LEADS[-1])), len(dates) - 1)
    fleet = read_ws100(z, names, cells, first - 1, last) @ (cap_cell / cap_cell.sum())
    fleet = pd.Series(0.5 * (fleet[:-1] + fleet[1:]), index=dates[first:last + 1])
    reg = np.digitize(fleet.reindex(pd.DatetimeIndex(vt.ravel())).to_numpy().reshape(N, L), REGIMES) - 1
    sel = np.ones(len(LEADS), bool)
    labels = [f"{lo:g}-{hi:g}" if np.isfinite(hi) else f"{lo:g}+" for lo, hi in zip(REGIMES[:-1], REGIMES[1:])]
    share = [((reg == g) & ok)[:, sel].sum() / ok[:, sel].sum() for g in range(len(labels))]
    print(f"\nBy regime, CERRA truth fleet ws100 (m/s), +{LEADS[0]}..+{LEADS[-1]} h: MAE % / bias MW")
    print(f"  {'method':{w}s}  " + "  ".join(f"{lab + ' m/s':>15s}" for lab in labels))
    print(f"  {'share of cases':{w}s}  " + "  ".join(f"{s:15.1%}" for s in share))
    for n in methods:
        cells_txt = []
        for g in range(len(labels)):
            m = ((reg == g) & ok)[:, sel]
            e = err[n][:, sel][m]
            cells_txt.append(f"{np.abs(e).mean() / cap * 100:6.2f} / {e.mean():+6.0f}")
        print(f"  {n:{w}s}  " + "  ".join(f"{c:>15s}" for c in cells_txt))

    summary = []                                       # Table 2: pooled over all leads, overall and per regime
    for window, wsel in ((f"{LEADS[0]}-{LEADS[-1]}", np.ones(len(LEADS), bool)),):
        for n in methods:
            for g, lab in [(None, "all"), *enumerate(labels)]:
                m = ok[:, wsel] if g is None else ((reg == g) & ok)[:, wsel]
                e = err[n][:, wsel][m]
                summary.append({"leads_h": window, "regime": lab, "method": n, "n": e.size,
                                "share": m.sum() / ok[:, wsel].sum(), "mae_pct": np.abs(e).mean() / cap * 100,
                                "rmse_pct": np.sqrt((e ** 2).mean()) / cap * 100, "bias_MW": e.mean()})
    write_csv(pd.DataFrame(summary), f"power_{REGION}_summary", index=False)

    def score(e):
        e = e[np.isfinite(e)]
        return (np.sqrt((e ** 2).mean()) if PLOT_METRIC == "rmse" else np.abs(e).mean()) / cap * 100

    name = PLOT_METRIC.upper()
    print(f"\n{name} per lead, % of {cap:.0f} MW")
    print(f"  {'method':{w}s}  " + "  ".join(f"{h:>5d}h" for h in LEADS))
    mae = {n: np.array([score(err[n][:, k]) for k in range(L)]) for n in methods}
    for n in methods:
        print(f"  {n:{w}s}  " + "  ".join(f"{v:6.2f}" for v in mae[n]))

    if SAVE_DATA:
        save_data(inits, pred, obs_vt, ok, reg, labels, fleet.reindex(pd.DatetimeIndex(vt.ravel())).to_numpy().reshape(N, L),
                  methods, cap)

    fig, ax = plt.subplots(figsize=(7, 4.2), layout="constrained")
    for n in methods:
        ax.plot(LEADS, mae[n], **style(n))
    ax.set(xlabel="lead time (h)", ylabel=f"{name} [% of {cap:.0f} MW]", xticks=LEADS,
           title=f"{REGION} total power, test year, {ok.any(1).sum()} inits")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    out = HERE / f"power_{REGION}{'' if PLOT_METRIC == 'mae' else '_' + PLOT_METRIC}.png"
    fig.savefig(out, dpi=150)
    print(f"\nsaved {out.relative_to(ROOT)}")

    fig, axs = plt.subplots(2, 2, figsize=(11, 7.5), sharex=True, layout="constrained")
    for g, ax in enumerate(axs.ravel()):
        m = (reg == g) & ok
        for n in methods:
            ax.plot(LEADS, [score(err[n][m[:, k], k]) for k in range(L)], **style(n))
        ax.set(title=f"{labels[g]} m/s  ({share[g]:.0%} of cases)", ylabel=f"{name} [% of {cap:.0f} MW]", xticks=LEADS)
        ax.grid(alpha=0.3)
    for ax in axs[1]:
        ax.set_xlabel("lead time (h)")
    axs[0, 0].legend(fontsize=7)
    fig.suptitle(f"{REGION} total power by CERRA truth wind regime, test year")
    out = HERE / f"power_{REGION}_regimes{'' if PLOT_METRIC == 'mae' else '_' + PLOT_METRIC}.png"
    fig.savefig(out, dpi=150)
    print(f"saved {out.relative_to(ROOT)}")

    if SEASONS:
        seasons = ["DJF", "MAM", "JJA", "SON"]
        sea = pd.DatetimeIndex(vt.ravel()).month.to_numpy().reshape(N, L) % 12 // 3
        share = [((sea == q) & ok).sum() / ok.sum() for q in range(len(seasons))]
        print(f"\nBy season of the valid time, +{LEADS[0]}..+{LEADS[-1]} h: MAE % / bias MW")
        print(f"  {'method':{w}s}  " + "  ".join(f"{lab:>15s}" for lab in seasons))
        print(f"  {'share of cases':{w}s}  " + "  ".join(f"{q:15.1%}" for q in share))
        season_mae = {}
        for n in methods:
            season_mae[n] = [np.abs(err[n][(sea == q) & ok]).mean() / cap * 100 for q in range(len(seasons))]
            bias = [err[n][(sea == q) & ok].mean() for q in range(len(seasons))]
            print(f"  {n:{w}s}  " + "  ".join(f"{a:6.2f} / {b:+6.0f}" for a, b in zip(season_mae[n], bias)))
        for ref in DIRECT:
            print(f"\nMAE of {ref} relative to each method, per season: (1 - MAE {ref} / MAE method), %")
            print(f"  {'method':{w}s}  " + "  ".join(f"{lab:>7s}" for lab in seasons))
            for n in methods:
                if n != ref:
                    print(f"  {n:{w}s}  " + "  ".join(f"{100 * (1 - a / b):+7.1f}"
                                                      for a, b in zip(season_mae[ref], season_mae[n])))

        season_rows = []
        fig, axs = plt.subplots(2, 2, figsize=(11, 7.5), sharex=True, layout="constrained")
        for q, ax in enumerate(axs.ravel()):
            m = (sea == q) & ok
            for n in methods:
                e = err[n][m]
                season_rows.append({"season": seasons[q], "lead_h": "all", "method": n, "n": e.size,
                                    "mae_pct": np.abs(e).mean() / cap * 100,
                                    "rmse_pct": np.sqrt((e ** 2).mean()) / cap * 100, "bias_MW": e.mean()})
                for k, h in enumerate(LEADS):
                    e = err[n][m[:, k], k]
                    season_rows.append({"season": seasons[q], "lead_h": h, "method": n, "n": e.size,
                                        "mae_pct": np.abs(e).mean() / cap * 100,
                                        "rmse_pct": np.sqrt((e ** 2).mean()) / cap * 100, "bias_MW": e.mean()})
                ax.plot(LEADS, [score(err[n][m[:, k], k]) for k in range(L)], **style(n))
            ax.set(title=f"{seasons[q]}  ({share[q]:.0%} of cases)", ylabel=f"{name} [% of {cap:.0f} MW]", xticks=LEADS)
            ax.grid(alpha=0.3)
        for ax in axs[1]:
            ax.set_xlabel("lead time (h)")
        axs[0, 0].legend(fontsize=7)
        fig.suptitle(f"{REGION} total power by season of the valid time, test year")
        out = HERE / f"power_{REGION}_seasons{'' if PLOT_METRIC == 'mae' else '_' + PLOT_METRIC}.png"
        fig.savefig(out, dpi=150)
        print(f"\nsaved {out.relative_to(ROOT)}")
        write_csv(pd.DataFrame(season_rows), f"power_{REGION}_seasons", index=False)


if __name__ == "__main__":
    main()
