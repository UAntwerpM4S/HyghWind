#!/usr/bin/env python3
"""Is HyghWind's change local to the farms, or domain-wide? Bias by distance from the BE farms (Fig. 9a).

    python verification/biasring.py                          # HyghWind against RegularWeather
    python verification/biasring.py <run> <reference>        # run names or forecast folders

Every inner cell is put in one group by its distance from the nearest Belgian farm cell:

    BE farm cells | <= 10 km | 10-20 km | 20-50 km | 50-100 km | 100-200 km | > 200 km

UK farm cells are left out: they carry a power target too, and would put trained cells into the
rings. For each group, variable and lead: bias (forecast - CERRA), RMSE and centred RMSE
sqrt(RMSE^2 - bias^2), for both runs on the inits they share, and the run's bias minus the
reference's. A step at the farm cells with flat rings means the change is local to where power
is trained; a smooth decay with distance means it spreads through the processor; flat everywhere
means it is not about the farms.

Prints every number; saves verification/biasring_<run>_<ref>.png and, with SAVE_DATA, the table as
verification/data/biasring_<run>_<ref>.csv.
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

from scorecard import test_files, to_180

VARS = ["ws100", "ws10", "z_500", "t_850"]   # any CERRA variables; these are Fig. 9a's panels
RINGS = [10.0, 20.0, 50.0, 100.0, 200.0]     # km from the nearest BE farm cell
LEADS = list(range(3, 37, 3))
SHOW_LEADS = [3, 12, 24, 36]
N_WORKERS = 8
SAVE_DATA = True                             # also write the table as CSV to verification/data/

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
import paths  # noqa: E402


def score_block(args):
    """Squared-error sum, error sum and count per variable, lead and group over a block of inits."""
    files, truth_path, t2f, onehot = args
    truth = open_dataset(truth_path)
    d2i = {pd.Timestamp(d): i for i, d in enumerate(truth.dates)}
    vidx = [truth.name_to_index[v] for v in VARS]
    V, L, G = len(VARS), len(LEADS), onehot.shape[1]
    sse, se, n = (np.zeros((V, L, G)) for _ in range(3))
    cache = {}
    for init, path in files:
        cache = {t: a for t, a in cache.items() if t > init}
        with xr.open_dataset(path) as f:
            pos = {pd.Timestamp(t): j for j, t in enumerate(f.time.values)}
            fc = np.stack([f[v].values[:, t2f] for v in VARS], 1)
        for k, h in enumerate(LEADS):
            vt = init + pd.Timedelta(hours=h)
            if vt not in pos or vt not in d2i:
                continue
            if vt not in cache:
                cache[vt] = truth[d2i[vt]][vidx, 0, :]
            d = fc[pos[vt]].astype(np.float64) - cache[vt]
            ok = np.isfinite(d)
            dz = np.where(ok, d, 0.0)
            sse[:, k] += (dz * dz) @ onehot
            se[:, k] += dz @ onehot
            n[:, k] += ok.astype(np.float64) @ onehot
    return sse, se, n


def main():
    run, ref = (sys.argv[1:3] if len(sys.argv) == 3 else ("HyghWind", "RegularWeather"))
    k = paths.locations()
    (rl, rd, rf), (ql, qd, qf) = test_files(run), test_files(ref)
    names_common = sorted(set(rf) & set(qf))
    print(f"{rl}: {len(rf)} forecasts | {ql}: {len(qf)} forecasts | {len(names_common)} common inits")

    truth = open_dataset(k["cerra_power"])
    lat, lon = np.asarray(truth.latitudes, float), to_180(truth.longitudes)
    with xr.open_dataset(rf[names_common[0]]) as f:
        flat, flon = np.asarray(f.latitude.values, float), to_180(f.longitude.values)
    dist, t2f = cKDTree(np.c_[flon, flat]).query(np.c_[lon, lat], k=1)
    assert flat.size == lat.size and dist.max() < 1e-4, "forecast grid != CERRA grid"

    tt = pd.read_csv(ROOT / "data" / "power" / "turbines.csv")
    coslat = np.cos(np.radians(lat.mean()))
    _, tc = cKDTree(np.c_[lon * coslat, lat]).query(
        np.c_[to_180(tt.longitude) * coslat, tt.latitude.to_numpy()], k=1)
    be, uk = np.unique(tc[tt.region.values == "BE"]), np.unique(tc[tt.region.values == "UK"])

    ck = np.cos(np.radians(lat[be].mean()))
    dbe, _ = cKDTree(np.c_[lon[be] * ck, lat[be]]).query(np.c_[lon * ck, lat], k=1)
    km = dbe * 111.195
    grp = np.full(lat.size, len(RINGS) + 1)
    for g, edge in reversed(list(enumerate(RINGS))):
        grp[km <= edge] = g + 1
    grp[uk] = -1
    grp[be] = 0
    groups = (["BE farm cells"] + [f"<= {RINGS[0]:.0f} km"]
              + [f"{RINGS[i - 1]:.0f}-{RINGS[i]:.0f} km" for i in range(1, len(RINGS))] + [f"> {RINGS[-1]:.0f} km"])
    G = len(groups)
    onehot = np.zeros((lat.size, G))
    keep = grp >= 0
    onehot[np.nonzero(keep)[0], grp[keep]] = 1.0
    counts = onehot.sum(0).astype(int)
    print("\ncell groups, by distance from the nearest BE farm cell:")
    for g, nm in enumerate(groups):
        print(f"  {nm:15s} {counts[g]:7d} cells")
    print(f"  {'UK farm cells':15s} {(~keep).sum():7d} cells (left out)\n")

    stats = {}
    for label, files in ((rl, rf), (ql, qf)):
        items = sorted((pd.to_datetime(nm[9:23], format="%Y%m%d%H%M%S"), files[nm]) for nm in names_common)
        blocks = [b for b in np.array_split(np.arange(len(items)), N_WORKERS * 4) if b.size]
        with Pool(N_WORKERS) as pool:
            parts = pool.map(score_block, [([items[i] for i in b], k["cerra_power"], t2f, onehot) for b in blocks])
        sse, se, n = (sum(p[i] for p in parts) for i in range(3))
        rmse, bias = np.sqrt(sse / n), se / n
        stats[label] = {"bias": bias, "rmse": rmse, "crmse": np.sqrt(np.maximum(rmse ** 2 - bias ** 2, 0))}

    ki = [LEADS.index(h) for h in SHOW_LEADS]
    for v, name in enumerate(VARS):
        print("=" * 96)
        print(f"{name}   bias = forecast - CERRA   (rmse / centred rmse in brackets at +{SHOW_LEADS[-1]} h)")
        print(f"{'group':15s} {'run':22s}" + "".join(f"{f'+{h}h':>10s}" for h in SHOW_LEADS) + "    rmse   crmse")
        for g, nm in enumerate(groups):
            for label in (ql, rl):
                s = stats[label]
                print(f"{nm if label == ql else '':15s} {label:22s}" + "".join(f"{s['bias'][v, kk, g]:10.4f}" for kk in ki)
                      + f"  {s['rmse'][v, ki[-1], g]:7.4f} {s['crmse'][v, ki[-1], g]:7.4f}")
            dl = stats[rl]["bias"][v, :, g] - stats[ql]["bias"][v, :, g]
            print(f"{'':15s} {'difference':22s}" + "".join(f"{dl[kk]:10.4f}" for kk in ki))
        print()

    tag = f"{rl}_{ql}".replace("/", "-")
    if SAVE_DATA:
        d = HERE / "data"
        d.mkdir(exist_ok=True)
        rows = [{"run": label, "group": nm, "variable": name, "lead_h": h,
                 **{q: stats[label][q][v, kk, g] for q in ("bias", "rmse", "crmse")}}
                for label in (rl, ql) for g, nm in enumerate(groups) for v, name in enumerate(VARS)
                for kk, h in enumerate(LEADS)]
        pd.DataFrame(rows).to_csv(d / f"biasring_{tag}.csv", index=False, float_format="%.6g")
        print(f"saved data: {d.relative_to(ROOT)}/biasring_{tag}.csv")

    ncol = min(3, len(VARS))
    nrow = -(-len(VARS) // ncol)
    fig, axs = plt.subplots(nrow, ncol, figsize=(5 * ncol, 3.75 * nrow), layout="constrained", squeeze=False)
    for ax in axs.ravel()[len(VARS):]:
        ax.axis("off")
    for ax, (v, name) in zip(axs.ravel(), enumerate(VARS)):
        for kk, h in zip(ki, SHOW_LEADS):
            ax.plot(range(G), stats[rl]["bias"][v, kk] - stats[ql]["bias"][v, kk], "o-", ms=4, label=f"+{h} h")
        ax.axhline(0, color="0.5", lw=1)
        ax.set_xticks(range(G), groups, rotation=25, ha="right", fontsize=7)
        ax.set(title=name, ylabel=f"bias {rl} - bias {ql}")
        ax.grid(alpha=0.3)
    axs[0, 0].legend(fontsize=7)
    fig.suptitle(f"{rl} minus {ql}: bias by distance from the BE farm cells, {len(names_common)} inits")
    out = HERE / f"biasring_{tag}.png"
    fig.savefig(out, dpi=150)
    print(f"saved {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
