#!/usr/bin/env python3
"""Weather scorecard on the test year: RMSE per variable and lead, whole domain and Belgian farm cells.

    python verification/scorecard.py RegularWeather                 # absolute RMSE
    python verification/scorecard.py Wx25CF300NoForcing RegularWeather   # skill of the first against the last
    python verification/scorecard.py RegularWeather /path/to/old/forecasts

A run name reads inference/<run>/test/<epoch>/ (exactly one epoch folder); a folder path reads the
forecast_*.nc in that folder, labelled <parent>/<folder>; a folder written by inference/reduce.py is
scored from its stored error sums, the same numbers. With several runs only
the inits every run has are scored, so the comparison is paired. Truth is CERRA (cerra_power).

    skill = RMSE_run / RMSE_reference - 1        negative = run better

Regions: "domain" = all 72 668 inner cells; REGION = the cells holding that region's farms ("BE",
"UK", or "all" for every farm), found as build_power.py found them. Prints every number; saves verification/scorecard_<runs>.png.

Each worker takes a block of consecutive inits and keeps only the truth times still ahead of
its current init, so every truth time is read about once per block and memory stays small.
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
from anemoi.datasets import open_dataset
from scipy.spatial import cKDTree

PL_VARS = ["z", "t", "u", "v", "q"]
LEVELS = [500, 600, 700, 750, 800, 850, 900, 950, 1000]
SFC_VARS = ["t2m", "msl", "ws10", "ws100", "mcc"]
LEADS = list(range(3, 37, 3))
REGION = "BE"                    # farm cells scored besides the domain: "BE", "UK" or "all" (every farm)
N_WORKERS = 8
CLIP = 0.10                      # colour limit of the skill heatmap, +-10 %
PRINT_LEADS = [3, 12, 24, 36]
SAVE_DATA = False                # also write every RMSE as CSV to verification/data/

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
import paths  # noqa: E402

VARS = [f"{v}_{lev}" for v in PL_VARS for lev in LEVELS] + SFC_VARS


def to_180(lon):
    return (np.asarray(lon, float) + 180.0) % 360.0 - 180.0


def test_files(run):
    if Path(run).is_dir():
        d = Path(run).resolve()
        return f"{d.parent.name}/{d.name}", d, {p.name: p for p in d.glob("forecast_*.nc")}
    dirs = sorted((ROOT / "inference" / run / "test").glob("e*"))
    if len(dirs) != 1:
        raise SystemExit(f"{run}: expected one epoch folder in inference/{run}/test, found {[d.name for d in dirs]}")
    return run, dirs[0], {p.name: p for p in dirs[0].glob("forecast_*.nc")}


def score_block(args):
    files, truth_path, t2f, be = args
    truth = open_dataset(truth_path)
    d2i = {pd.Timestamp(d): i for i, d in enumerate(truth.dates)}
    vidx = [truth.name_to_index[v] for v in VARS]
    V, L = len(VARS), len(LEADS)
    out = {r: (np.zeros((V, L)), np.zeros((V, L))) for r in ("domain", REGION)}
    cache = {}
    for init, path in files:
        cache = {t: a for t, a in cache.items() if t > init}
        with xr.open_dataset(path) as f:
            pos = {pd.Timestamp(t): j for j, t in enumerate(f.time.values)}
            fc = np.stack([f[v].values[:, t2f] for v in VARS], 1)          # (T, V, C)
        for k, h in enumerate(LEADS):
            vt = init + pd.Timedelta(hours=h)
            if vt not in pos or vt not in d2i:
                continue
            if vt not in cache:
                cache[vt] = truth[d2i[vt]][vidx, 0, :]
            d2 = (fc[pos[vt]].astype(np.float64) - cache[vt]) ** 2
            for r, cells in (("domain", slice(None)), (REGION, be)):
                x = d2[:, cells]
                ok = np.isfinite(x)
                out[r][0][:, k] += np.where(ok, x, 0).sum(1)
                out[r][1][:, k] += ok.sum(1)
    return out


def rmse(run_files, names, truth_path, t2f, be):
    files = sorted((pd.to_datetime(n[9:23], format="%Y%m%d%H%M%S"), run_files[n]) for n in names)
    blocks = [b for b in np.array_split(np.arange(len(files)), N_WORKERS * 4) if b.size]
    with Pool(N_WORKERS) as pool:
        parts = pool.map(score_block, [([files[i] for i in b], truth_path, t2f, be) for b in blocks])
    res = {}
    for r in ("domain", REGION):
        sse = sum(p[r][0] for p in parts)
        n = sum(p[r][1] for p in parts)
        res[r] = pd.DataFrame(np.sqrt(sse / n), index=VARS, columns=LEADS)
    return res


def is_reduced(path):
    with xr.open_dataset(path) as f:
        return "sse" in f


def rmse_reduced(run_files, names):
    """RMSE from inference/reduce.py's per-init sums, the same sums score_block adds up."""
    groups = {"BE": ["BE farm cells"], "UK": ["UK farm cells"], "all": ["BE farm cells", "UK farm cells"]}[REGION]
    sse = n = 0.0
    for nm in names:
        with xr.open_dataset(run_files[nm]) as f:
            sel = dict(score_variable=VARS, score_lead=LEADS)
            sse = sse + f.sse.sel(**sel).values
            n = n + f.n.sel(**sel).values
            order = list(f.score_group.values)
    region = [order.index(g) for g in groups]
    return {"domain": pd.DataFrame(np.sqrt(sse.sum(-1) / n.sum(-1)), index=VARS, columns=LEADS),
            REGION: pd.DataFrame(np.sqrt(sse[..., region].sum(-1) / n[..., region].sum(-1)), index=VARS, columns=LEADS)}


def heatmaps(ax_row, skill, title):
    kw = dict(cmap="RdBu_r", vmin=-CLIP, vmax=CLIP, aspect="auto", interpolation="nearest")
    im = None
    for p, var in enumerate(PL_VARS + ["surface"]):
        ax = ax_row[p]
        rows = [f"{var}_{lev}" for lev in LEVELS] if var != "surface" else SFC_VARS
        m = skill.loc[rows].to_numpy()
        im = ax.imshow(m, **kw)
        for (r, c), val in np.ndenumerate(m):
            ax.text(c, r, f"{100 * val:.0f}", ha="center", va="center", fontsize=5,
                    color="white" if abs(val) > 0.6 * CLIP else "black")
        ax.set_yticks(range(len(rows)), LEVELS if var != "surface" else SFC_VARS, fontsize=6)
        ax.set_xticks(range(len(LEADS))[1::2], LEADS[1::2], fontsize=6)
        ax.set_title(f"{title}: {var}", fontsize=8)
    return im


def main():
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    k = paths.locations()
    found = {label: (d, f) for label, d, f in map(test_files, sys.argv[1:])}
    runs = list(found)
    if len(runs) != len(sys.argv) - 1:
        raise SystemExit(f"two inputs share a label: {sys.argv[1:]}")
    names = sorted(set.intersection(*(set(f) for _, f in found.values())))
    if not names:
        raise SystemExit("no forecast init is common to all inputs")
    for r, (d, f) in found.items():
        print(f"{r}: {d}, {len(f)} forecasts")
    print(f"scoring {len(names)} inits common to all runs, leads +{LEADS[0]}..+{LEADS[-1]} h\n")

    reduced = {r: is_reduced(f[names[0]]) for r, (d, f) in found.items()}
    full = [r for r in runs if not reduced[r]]
    if full:
        truth = open_dataset(k["cerra_power"])
        tlat, tlon = np.asarray(truth.latitudes, float), to_180(truth.longitudes)
        with xr.open_dataset(found[full[0]][1][names[0]]) as f:
            flat, flon = np.asarray(f.latitude.values, float), to_180(f.longitude.values)
        dist, t2f = cKDTree(np.c_[flon, flat]).query(np.c_[tlon, tlat], k=1)
        assert flat.size == tlat.size and dist.max() < 1e-4, "forecast grid != CERRA grid"

        farms = pd.read_csv(ROOT / "data" / "power" / "farms.csv")
        tt = pd.read_csv(ROOT / "data" / "power" / "turbines.csv")
        tt = tt if REGION == "all" else tt[tt.farm.isin(farms[farms.region == REGION].farm)]
        coslat = np.cos(np.radians(tlat.mean()))
        _, cell = cKDTree(np.c_[tlon * coslat, tlat]).query(
            np.c_[to_180(tt.longitude) * coslat, tt.latitude.to_numpy()], k=1)
        be = np.unique(cell)
        print(f"regions: domain {tlat.size} cells, {REGION} {be.size} farm cells\n")
    if any(reduced.values()):
        print(f"from inference/reduce.py sums: {', '.join(r for r in runs if reduced[r])}\n")

    scores = {r: rmse_reduced(found[r][1], names) if reduced[r] else rmse(found[r][1], names, k["cerra_power"], t2f, be)
              for r in runs}
    pd.set_option("display.width", 200)
    for r in runs:
        for reg in ("domain", REGION):
            print(f"RMSE  {r}  {reg}   (leads in h)")
            print(scores[r][reg][PRINT_LEADS].to_string(float_format=lambda x: f"{x:.4g}"))
            print()

    if SAVE_DATA:
        d = HERE / "data"
        d.mkdir(exist_ok=True)
        rows = [{"run": r, "region": reg, "variable": v, "lead_h": h, "rmse": scores[r][reg].loc[v, h]}
                for r in runs for reg in ("domain", REGION) for v in VARS for h in LEADS]
        f = d / f"scorecard_{'_'.join(runs).replace('/', '-')}.csv"
        pd.DataFrame(rows).to_csv(f, index=False, float_format="%.6g")
        print(f"saved data: {f.relative_to(ROOT)}  (skill = rmse_run / rmse_ref - 1, ref = last run)\n")

    out = HERE / f"scorecard_{'_'.join(runs).replace('/', '-')}.png"
    if len(runs) == 1:
        s = scores[runs[0]]
        show = ["z_500", "z_850", "t_850", "u_850", "q_850", "msl", "t2m", "ws10", "ws100", "mcc"]
        fig, axs = plt.subplots(2, 5, figsize=(16, 6), layout="constrained")
        for ax, v in zip(axs.ravel(), show):
            ax.plot(LEADS, s["domain"].loc[v], "o-", ms=3, label="domain")
            ax.plot(LEADS, s[REGION].loc[v], "s--", ms=3, label=f"{REGION} farm cells")
            ax.set(title=v, xlabel="lead (h)", ylabel="RMSE")
            ax.grid(alpha=0.3)
        axs[0, 0].legend(fontsize=7)
        fig.suptitle(f"{runs[0]}: test-year RMSE vs CERRA, {len(names)} inits")
    else:
        ref = runs[-1]
        fig, axs = plt.subplots(2 * (len(runs) - 1), len(PL_VARS) + 1,
                                figsize=(3.2 * (len(PL_VARS) + 1), 3.6 * 2 * (len(runs) - 1)),
                                layout="constrained", squeeze=False)
        row = 0
        for r in runs[:-1]:
            for reg in ("domain", REGION):
                skill = scores[r][reg] / scores[ref][reg] - 1
                print(f"SKILL {r} vs {ref}  {reg}  (%, negative = {r} better)")
                print((100 * skill[PRINT_LEADS]).round(1).to_string())
                print(f"  mean over all variables and leads: {100 * skill.to_numpy().mean():+.2f} %\n")
                im = heatmaps(axs[row], skill, f"{r} vs {ref}, {reg}")
                row += 1
        fig.colorbar(im, ax=axs, shrink=0.6, label=f"RMSE / RMSE_{ref} - 1")
    fig.savefig(out, dpi=150)
    print(f"saved {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
