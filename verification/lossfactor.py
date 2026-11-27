#!/usr/bin/env python3
"""Wake loss factor: observed / expected BE power per (wind speed, wind direction) bin.

    python verification/lossfactor.py

Expected = the farms' measured power curves (power.fit_curves, direction-agnostic) on CERRA ws100, as
the window mean 1/2[ws(t-3h) + ws(t)] per farm, the convention the observations use. Direction = CERRA
wdir100 (where the wind comes FROM), from the window- and capacity-weighted mean of its sin/cos over
the farm cells. Factor = sum(observed) / sum(expected) over the cases in a bin: < 1 is less power than
the curve gives at that speed; if that depends on direction, it is the wake signature.

The curve is fitted over all directions on the same data, so the factors average about 1: they show
which directions lose more than average, not the absolute wake loss. A direction-dependent bias of
CERRA's wind shows up the same way.

Fleet: BE total on the capacity-weighted fleet ws100, only cases where every farm reports.
Per farm: each farm on its own ws100, pooled over WAKE_RANGE, against the fleet direction.
Saves verification/lossfactor_BE.png and verification/data/lossfactor_BE_{fleet,farms}.csv.
"""

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import zarr

PERIOD = ("2020-01-01 00:00", "2024-01-31 21:00")   # curve fit and factors (= power.CURVE_FIT)
SPEED_EDGES = np.arange(3.0, 26.0, 1.0)               # m/s; below cut-in the expected power is ~0
SECTORS = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
WAKE_RANGE = (6.0, 12.0)                              # m/s, per-sector and per-farm factors
MIN_N = 30                                            # fewer cases -> blank
COLOR_LIM = None                                      # heatmap colour range 1 +- COLOR_LIM; None = auto
REGION = "BE"

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import power  # noqa: E402
import paths  # noqa: E402


def read(z, names, var, cells, a, b):
    """(time, var, cell) for dates[a..b]."""
    k = [names.index(v) for v in var]

    def one(s):
        return s, z["data"].get_orthogonal_selection((slice(s, min(s + 512, b + 1)), k, 0, cells))

    x = np.empty((b + 1 - a, len(k), cells.size), np.float32)
    with ThreadPoolExecutor(8) as pool:
        for s, blk in pool.map(one, range(a, b + 1, 512)):
            x[s - a:s - a + blk.shape[0]] = blk
    return x


def factor(o, e, m):
    n = int(m.sum())
    return (o[m].sum() / e[m].sum() if n >= MIN_N and e[m].sum() > 0 else np.nan), n


def main():
    k = paths.locations()
    z = zarr.open(str(k["cerra_power"]), mode="r")
    names = list(z.attrs["variables"])
    dates = pd.DatetimeIndex(z["dates"][:])
    lat, lon = np.asarray(z["latitudes"][:], float), power.to_180(z["longitudes"][:])
    farms, cells, G = power.farm_cells(lat, lon, REGION)
    W, w = G / G.sum(1, keepdims=True), G.sum(0) / G.sum()

    obs = pd.read_csv(ROOT / "data" / "power" / "power_obs.csv", index_col=0, parse_dates=True)
    obs.index = obs.index.tz_convert(None)
    curves = power.fit_curves(z, names, dates, cells, W, obs, farms, window=PERIOD)

    a, b = (dates.get_loc(pd.Timestamp(t)) for t in PERIOD)
    x = read(z, names, ["ws100", "wdir100_sin", "wdir100_cos"], cells, a, b)
    win = np.full_like(x, np.nan)
    win[1:] = 0.5 * (x[:-1] + x[1:])
    farm_ws, fleet_ws = win[:, 0] @ W.T, win[:, 0] @ w
    frm = (np.degrees(np.arctan2(win[:, 1] @ w, win[:, 2] @ w)) + 360.0) % 360.0
    width = 360.0 / len(SECTORS)
    sec = ((np.nan_to_num(frm) + width / 2) // width).astype(int) % len(SECTORS)

    o = obs[farms.farm].reindex(dates[a:b + 1]).to_numpy(float)
    e = np.column_stack([np.interp(farm_ws[:, i], xs, ys, left=0.0, right=ys[-1])
                         for i, (xs, ys) in enumerate(curves)])
    ok = np.isfinite(o).all(1) & np.isfinite(e).all(1) & np.isfinite(frm)
    O, E = o.sum(1), e.sum(1)
    sb = np.digitize(fleet_ws, SPEED_EDGES) - 1
    print(f"\n{REGION} fleet: {ok.sum()} cases, {PERIOD[0][:10]} .. {PERIOD[1][:10]}, "
          f"overall factor {O[ok].sum() / E[ok].sum():.3f}")

    S, B = len(SECTORS), len(SPEED_EDGES) - 1
    F, rows = np.full((S, B), np.nan), []
    print(f"\nobserved / curve, fleet ws100 bins x direction FROM (blank: < {MIN_N} cases)")
    print(f"{'ws100':>7s} " + " ".join(f"{s:>6s}" for s in SECTORS + ["all"]))
    for j in range(B):
        line = []
        for s in range(S + 1):
            m = ok & (sb == j) & ((sec == s) if s < S else True)
            f, n = factor(O, E, m)
            if s < S:
                F[s, j] = f
            rows.append({"ws_lo": SPEED_EDGES[j], "ws_hi": SPEED_EDGES[j + 1],
                         "sector": SECTORS[s] if s < S else "all", "n": n, "factor": f})
            line.append(f"{f:6.3f}" if np.isfinite(f) else " " * 6)
        print(f"{SPEED_EDGES[j]:3.0f}-{SPEED_EDGES[j + 1]:<3.0f} " + " ".join(line))
    power.write_csv(pd.DataFrame(rows), f"lossfactor_{REGION}_fleet", index=False)

    in_wake = (fleet_ws >= WAKE_RANGE[0]) & (fleet_ws < WAKE_RANGE[1])
    fleet_sec = [factor(O, E, ok & in_wake & (sec == s)) for s in range(S)]
    print(f"\nfleet ws100 {WAKE_RANGE[0]:g}-{WAKE_RANGE[1]:g} m/s, per sector (factor, cases):")
    print("  " + "  ".join(f"{SECTORS[s]} {f:.3f} ({n})" for s, (f, n) in enumerate(fleet_sec)))

    frows, Ff, Fall = [], np.full((len(farms), S), np.nan), np.full(len(farms), np.nan)
    for i, name in enumerate(farms.farm):
        good = (np.isfinite(o[:, i]) & np.isfinite(e[:, i]) & np.isfinite(frm)
                & (farm_ws[:, i] >= WAKE_RANGE[0]) & (farm_ws[:, i] < WAKE_RANGE[1]))
        Fall[i], _ = factor(o[:, i], e[:, i], good)
        for s in range(S):
            Ff[i, s], n = factor(o[:, i], e[:, i], good & (sec == s))
            frows.append({"farm": name, "sector": SECTORS[s], "n": n, "factor": Ff[i, s],
                          "pct_vs_all_directions": 100 * (Ff[i, s] / Fall[i] - 1)})
    power.write_csv(pd.DataFrame(frows), f"lossfactor_{REGION}_farms", index=False)

    rel = 100 * (Ff / Fall[:, None] - 1)       # % more (+) or less (-) power than the farm's all-direction mean
    print(f"\nper farm, own ws100 {WAKE_RANGE[0]:g}-{WAKE_RANGE[1]:g} m/s: % power vs the same farm "
          f"at the same speed, all directions")
    print(f"{'farm':14s} " + " ".join(f"{s:>5s}" for s in SECTORS))
    for i, name in enumerate(farms.farm):
        print(f"{name:14s} " + " ".join(f"{r:+5.0f}" if np.isfinite(r) else " " * 5 for r in rel[i]))

    tt = pd.read_csv(ROOT / "data" / "power" / "turbines.csv")
    pos = tt.groupby("farm")[["longitude", "latitude"]].mean().loc[farms.farm]
    lim = COLOR_LIM or np.nanmax(np.abs(rel))
    layout = {"NW": (0, 0), "N": (0, 1), "NE": (0, 2), "W": (1, 0), "E": (1, 2),
              "SW": (2, 0), "S": (2, 1), "SE": (2, 2)}
    fig, axes = plt.subplots(3, 3, figsize=(10, 10))
    for s, name in enumerate(SECTORS):
        ax = axes[layout[name]]
        sc = ax.scatter(pos.longitude, pos.latitude, c=rel[:, s], cmap="RdBu", vmin=-lim, vmax=lim,
                        s=380, edgecolor="k")
        for i in range(len(farms)):
            if np.isfinite(rel[i, s]):
                ax.text(pos.longitude.iloc[i], pos.latitude.iloc[i], f"{rel[i, s]:+.0f}",
                        ha="center", va="center", fontsize=7.5)
        frm_rad = np.radians(45 * SECTORS.index(name))       # arrow in the empty NE corner, blowing downwind
        dx, dy = 0.09 * np.sin(frm_rad), 0.09 * np.cos(frm_rad)
        ax.annotate("", xy=(0.8 - dx, 0.8 - dy), xytext=(0.8 + dx, 0.8 + dy),
                    xycoords="axes fraction", arrowprops=dict(arrowstyle="-|>", lw=3, color="0.3"))
        ax.set_title(f"wind from {name}", fontsize=12)
        ax.set_xlim(pos.longitude.min() - 0.12, pos.longitude.max() + 0.12)
        ax.set_ylim(pos.latitude.min() - 0.08, pos.latitude.max() + 0.08)
        ax.set_aspect(1 / np.cos(np.radians(pos.latitude.mean())))
        ax.set_xticks([])
        ax.set_yticks([])
    c = axes[1, 1]
    c.scatter(pos.longitude, pos.latitude, s=380, c="0.85", edgecolor="k")
    for i, name in enumerate(farms.farm):
        c.text(pos.longitude.iloc[i] + 0.03, pos.latitude.iloc[i], name, fontsize=8, va="center")
    c.set_title("farms", fontsize=12)
    c.set_xlim(axes[0, 0].get_xlim())
    c.set_ylim(axes[0, 0].get_ylim())
    c.set_aspect(axes[0, 0].get_aspect())
    c.set_xticks([])
    c.set_yticks([])
    fig.colorbar(sc, ax=axes, shrink=0.5, label="% power vs the same farm at the same wind speed, all directions")
    fig.suptitle(f"{REGION} farms: power by wind direction, CERRA ws100 {WAKE_RANGE[0]:g}-{WAKE_RANGE[1]:g} m/s, "
                 f"{PERIOD[0][:4]}-{PERIOD[1][:4]}\nred = less power than usual (arrow: where the wind comes from)")
    out = HERE / f"lossfactor_{REGION}_map.png"
    fig.savefig(out, dpi=150)
    print(f"\nsaved {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
