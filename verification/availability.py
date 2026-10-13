#!/usr/bin/env python3
"""Availability audit: does a farm underproduce when the wind says it should be at rated?

    python verification/availability.py

Above rated wind a farm should sit at its plateau. Every case it does not is an outage, a
curtailment or a derate -- not in the weather, so no forecast can see it. Counted per farm, for
the window the measured curves are fitted on (power.CURVE_FIT) and for the test year power.py
scores, so a farm that behaves differently in the test year shows up.

Plateau and rated wind come from each farm's own measured curve (power.fit_curves): rated is the
first bin reaching RATED_FRAC of the plateau, never below WS_FLOOR. Wind is CERRA truth ws100 at
the farm cells, window mean over the observation's [t-3h, t). This audits the farm, not a model.

Prints per farm and period: cases above rated, median output / plateau, share below each
SHORTFALL fraction, mean MW lost. Saves verification/availability_BE.png (monthly median).
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import zarr

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
import paths  # noqa: E402
from power import CURVE_FIT, farm_cells, fit_curves, read_ws100, to_180  # noqa: E402

REGION = "BE"
TEST = ("2024-08-01 00:00", "2025-07-31 21:00")
RATED_FRAC = 0.98
WS_FLOOR = 11.0
SHORTFALL = (0.90, 0.50, 0.10)
MIN_MONTH = 8


def main():
    k = paths.locations()
    z = zarr.open(str(k["cerra_power"]), mode="r")
    names = list(z.attrs["variables"])
    dates = pd.DatetimeIndex(z["dates"][:])
    lat, lon = np.asarray(z["latitudes"][:], float), to_180(z["longitudes"][:])
    farms, cells, G = farm_cells(lat, lon, REGION)
    W = G / G.sum(1, keepdims=True)

    obs = pd.read_csv(ROOT / "data" / "power" / "power_obs.csv", index_col=0, parse_dates=True)
    obs.index = obs.index.tz_convert(None)
    curves = fit_curves(z, names, dates, cells, W, obs, farms)

    plateau = np.array([ys.max() for _, ys in curves])
    rated = np.array([max(xs[ys >= RATED_FRAC * ys.max()][0], WS_FLOOR) for xs, ys in curves])

    a, b = dates.get_loc(pd.Timestamp(CURVE_FIT[0])), dates.get_loc(pd.Timestamp(TEST[1]))
    ws = read_ws100(z, names, cells, a - 1, b) @ W.T
    win = 0.5 * (ws[:-1] + ws[1:])
    times = dates[a:b + 1]
    periods = {"train": times <= pd.Timestamp(CURVE_FIT[1]),
               "test": (times >= pd.Timestamp(TEST[0])) & (times <= pd.Timestamp(TEST[1]))}

    print(f"\n{REGION}: {len(farms)} farms, curves {CURVE_FIT[0][:10]} .. {CURVE_FIT[1][:10]}, "
          f"test {TEST[0][:10]} .. {TEST[1][:10]}\n")
    hdr = (f"{'farm':14s} {'plateau':>8s} {'rated':>6s} {'period':>6s} {'cases':>6s} {'median':>7s}"
           + "".join(f"{'<' + str(int(100 * s)) + '%':>7s}" for s in SHORTFALL) + f" {'lost MW':>8s}")
    print(hdr)
    print("-" * len(hdr))
    med, below50, monthly = {}, {}, {}
    for i, f in enumerate(farms.farm):
        o = obs[f].reindex(times).to_numpy(float)
        above = np.isfinite(o) & (win[:, i] >= rated[i])
        for pname, pm in periods.items():
            m = above & pm
            if not m.any():
                continue
            r = o[m] / plateau[i]
            med[f, pname], below50[f, pname] = np.median(r), (r < 0.5).mean()
            print(f"{f:14s} {plateau[i]:6.1f}MW {rated[i]:6.1f} {pname:>6s} {m.sum():6d} {np.median(r):7.3f}"
                  + "".join(f"{100 * (r < s).mean():6.1f}%" for s in SHORTFALL)
                  + f" {np.clip(plateau[i] - o[m], 0, None).mean():8.1f}")
        s = pd.Series(o[above] / plateau[i], index=times[above])
        g = s.groupby(s.index.to_period("M"))
        monthly[f] = g.median()[g.size() >= MIN_MONTH]

    print(f"\n{'farm':14s} {'median train':>13s} {'median test':>12s} {'change':>8s} "
          f"{'<50% train':>11s} {'<50% test':>10s}")
    delta = {}
    for f in farms.farm:
        if (f, "train") in med and (f, "test") in med:
            delta[f] = med[f, "test"] - med[f, "train"]
            print(f"{f:14s} {med[f, 'train']:13.3f} {med[f, 'test']:12.3f} {delta[f]:+8.3f} "
                  f"{100 * below50[f, 'train']:10.1f}% {100 * below50[f, 'test']:9.1f}%")
    print("\nlargest drops: " + ", ".join(f"{f} ({delta[f]:+.3f})" for f in sorted(delta, key=delta.get)[:3]))

    n = len(farms)
    ncol = int(np.ceil(np.sqrt(n)))
    nrow = int(np.ceil(n / ncol))
    fig, axs = plt.subplots(nrow, ncol, figsize=(3.9 * ncol, 2.8 * nrow), squeeze=False,
                            sharex=True, sharey=True, layout="constrained")
    for i, f in enumerate(farms.farm):
        ax = axs.ravel()[i]
        s = monthly[f]
        ax.plot(s.index.to_timestamp(), s.values, "o-", ms=3, lw=1.2, color="tab:blue")
        ax.axhline(1.0, color="0.4", lw=1, ls="--")
        ax.axvline(pd.Timestamp(TEST[0]), color="tab:red", lw=1.5)
        ax.set_title(f"{f} ({plateau[i]:.0f} MW, rated {rated[i]:.1f} m/s)", fontsize=9)
        ax.set_ylim(0, 1.15)
        ax.grid(alpha=0.3)
        if i % ncol == 0:
            ax.set_ylabel("output / plateau", fontsize=8)
    for ax in axs.ravel()[n:]:
        ax.axis("off")
    fig.suptitle("Monthly median output above rated wind / plateau (red: start of test year)")
    out = HERE / f"availability_{REGION}.png"
    fig.savefig(out, dpi=150)
    print(f"\nsaved {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
