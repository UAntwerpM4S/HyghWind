"""Turn the combined observations into the per-farm table the gridded target consumes.

    observations_3H.csv  (41 obs columns)  ->  power_obs.csv  (36 farm columns)

The raw file is keyed by ENTSO-E/Elexon obs column, not by farm. Walney1 and Walney2 are
separate columns but one farm here (a single OSM polygon covers both, and both are
51 x SWT-3.6-107), so they are summed. Seagreen, Moray East, Sheringham Shoal and
Kincardine are present but excluded from the farm set.

Power is extensive: if either Walney column is NaN the merged farm is NaN, since a known
and an unknown cannot be summed. The same rule applies downstream where farms share a cell.

A capacity factor above CF_MAX is physically impossible and indicates corrupt data, so
those samples are masked rather than trained on.

Units: mean MW over the three hours ENDING at the timestamp.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import paths  # noqa: E402

CFG = paths.load()

FARMS_CSV = CFG["out"]["power"] / "farms.csv"
RAW_CSV = CFG["out"]["power"] / "observations_3H.csv"
OUT_CSV = CFG["out"]["power"] / "power_obs.csv"

CF_MAX = 1.05


def main() -> None:
    src = RAW_CSV
    raw = pd.read_csv(src)
    raw["time"] = pd.to_datetime(raw["time"], utc=True)
    raw = raw.set_index("time").sort_index()

    farms = pd.read_csv(FARMS_CSV)

    missing = [c for _, r in farms.iterrows() for c in r.obs_columns.split(";")
               if c not in raw.columns]
    if missing:
        raise SystemExit(f"obs columns missing from {src.name}: {missing}")

    out = pd.DataFrame(index=raw.index)
    clamped = 0

    print(f"source: {src}")
    print(f"{'farm':18s} {'reg':>3s} {'cap MW':>7s} {'valid%':>7s} {'maxCF':>6s} {'meanCF':>7s}  cols")
    print("-" * 78)

    for _, r in farms.iterrows():
        cols = r.obs_columns.split(";")
        block = raw[cols].astype(float)

        # extensive: any contributor NaN -> the farm total is unknown
        s = block.sum(axis=1, min_count=len(cols))

        cf = s / r.capacity_mw
        bad = cf > CF_MAX
        clamped += int(bad.sum())
        s = s.mask(bad)

        out[r.farm] = s
        v = s.dropna()
        print(f"{r.farm:18s} {r.region:>3s} {r.capacity_mw:7.1f} "
              f"{100 * len(v) / len(s):6.1f}% {v.max() / r.capacity_mw:6.2f} "
              f"{v.mean() / r.capacity_mw:7.2f}  {'+'.join(cols)}")

    print("-" * 78)
    print(f"rows {len(out)}   {out.index.min()} -> {out.index.max()}")
    print(f"clamped as CF > {CF_MAX}: {clamped} sample(s)")

    # fleet totals only make sense where every farm reports, which is never; report per region
    for reg in ("BE", "UK"):
        f = farms[farms.region == reg]
        sub = out[f.farm.tolist()]
        any_valid = sub.notna().any(axis=1)
        all_valid = sub.notna().all(axis=1)
        print(f"{reg}: {len(f):2d} farms  timesteps with ANY farm reporting "
              f"{100 * any_valid.mean():5.1f}%   with ALL reporting {100 * all_valid.mean():5.1f}%")

    out.round(3).to_csv(OUT_CSV)
    print(f"\nwrote {OUT_CSV.name}  ({len(out)} rows x {len(out.columns)} farms, mean MW)")

    bad_cf = [c for c in out.columns
              if (out[c] / farms.set_index("farm").loc[c, "capacity_mw"]).max() > CF_MAX]
    if bad_cf:
        raise SystemExit(f"!! farms still exceeding CF {CF_MAX}: {bad_cf}")
    print("every farm's observed power stays within its nameplate capacity.")


if __name__ == "__main__":
    main()
