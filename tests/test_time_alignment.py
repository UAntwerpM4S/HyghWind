"""Are Belgium and the UK on the same time axis after the end-label shift?

Wind systems travel west to east, so the lag at which two farms' power series
correlate best grows with their longitude separation. Regressing that lag on
separation and reading the intercept removes advection and leaves the clock
offset. A one-step labelling error shows up as an intercept near +-1.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import paths  # noqa: E402

CFG = paths.load()
OBS = CFG["out"]["power"] / "observations_3H.csv"
FARMS = CFG["out"]["power"] / "farms.csv"
TURB = CFG["out"]["power"] / "turbines.csv"
YEARS = [2022, 2023]
MAX_LAG = 4


def best_lag(a, b):
    ok = a.notna() & b.notna()
    if ok.sum() < 500:
        return None
    a, b = a[ok].to_numpy(), b[ok].to_numpy()
    a, b = (a - a.mean()) / a.std(), (b - b.mean()) / b.std()
    lags = range(-MAX_LAG, MAX_LAG + 1)
    r = [np.corrcoef(a[MAX_LAG + k:len(a) - MAX_LAG + k], b[MAX_LAG:len(b) - MAX_LAG])[0, 1]
         for k in lags]
    return list(lags)[int(np.argmax(r))]


def main():
    obs = pd.read_csv(OBS, index_col=0, parse_dates=True)
    obs = obs[obs.index.year.isin(YEARS)]
    farms = pd.read_csv(FARMS)
    lon = pd.read_csv(TURB).groupby("farm").longitude.mean()

    col, region = {}, {}
    for _, r in farms.iterrows():
        cols = [c for c in str(r.obs_columns).split(";") if c in obs.columns]
        if cols and r.farm in lon.index:
            col[r.farm] = obs[cols].sum(axis=1, min_count=len(cols))
            region[r.farm] = r.region

    names = sorted(col)
    print(f"{len(names)} farms, {len(obs)} steps over {YEARS}\n")
    groups = {"BE-BE": [], "UK-UK": [], "BE-UK": []}
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            k = "BE-BE" if region[a] == region[b] == "BE" else \
                "UK-UK" if region[a] == region[b] == "UK" else "BE-UK"
            lag = best_lag(col[a], col[b])
            if lag is not None:
                groups[k].append((lon[b] - lon[a], lag))

    print(f"{'pair group':10s} {'n':>5s} {'slope':>9s} {'intercept':>10s}   verdict")
    fail = False
    for k, v in groups.items():
        if len(v) < 5:
            print(f"{k:10s} {len(v):5d}  too few pairs")
            continue
        d, l = np.array([x[0] for x in v]), np.array([x[1] for x in v])
        slope, icpt = np.polyfit(d, l, 1)
        ok = abs(icpt) < 0.5
        fail |= not ok
        print(f"{k:10s} {len(v):5d} {slope:9.4f} {icpt:10.4f}   "
              f"{'ok' if ok else 'MISALIGNED by ~1 step'}")

    print("\nintercept is the clock offset in 3-hour steps, advection removed.")
    sys.exit(1 if fail else 0)


if __name__ == "__main__":
    main()
