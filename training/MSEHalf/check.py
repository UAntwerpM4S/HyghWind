#!/usr/bin/env python3
"""TEMPORARY: is the Huber loss doing anything? Delete training/MSEHalf afterwards.

    python training/MSEHalf/check.py

Run after the fine-tune (finetune.yaml in this folder) has finished. It
  1. runs the test-year forecasts from the final checkpoint (e019) into training/MSEHalf/forecasts/,
  2. scores the Belgian total of its capacity factor on the paper's own cases (Table 3), next to
     HyghWind recomputed the same way (must give 5.46),
  3. runs the weather scorecard against HyghWind (domain and BE farm cells).
Re-running skips forecasts that exist. Uses forecast.py and scorecard.py unchanged; everything it
writes stays in this folder.
"""

import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "inference"))
sys.path.insert(0, str(ROOT / "verification"))
import forecast  # noqa: E402
import power  # noqa: E402
import scorecard  # noqa: E402

RUN = "MSEHalf"
EPOCH = 19
OUT = HERE / "forecasts" / RUN / f"e{EPOCH:03d}"
N_WORKERS = 8


def be_total(job):
    """Belgian total (MW) per valid time of one forecast: cf at the BE cells x the MW in each cell."""
    path, cells, mw = job
    with xr.open_dataset(path) as f:
        cf = f.capacityfactor.values[:, cells]
        times = pd.DatetimeIndex(f.time.values)
    return power.init_of(path), times, cf @ mw


def direct(folder, cells, mw):
    files = sorted(Path(folder).glob("forecast_*.nc"))
    with Pool(N_WORKERS) as pool:
        parts = pool.map(be_total, [(p, cells, mw) for p in files])
    rows = []
    for init, times, tot in parts:
        for t, v in zip(times, tot):
            h = int((t - init) / pd.Timedelta(hours=1))
            if h in power.LEADS:
                rows.append((init, h, v))
    return pd.DataFrame(rows, columns=["init", "lead_h", "pred"])


def main():
    # 1. forecasts
    ckpt = forecast.finetune_checkpoints(RUN)[EPOCH]
    forecast.output_dir = lambda ckpt, period: OUT
    forecast.run(ckpt, "test")

    # 2. power, on Table 3's paired cases
    cases = pd.read_csv(ROOT / "verification" / "data" / "power_BE_cases.csv", parse_dates=["init"])
    cases = cases[cases.paired]
    hw_dir, _ = power.test_files("HyghWind")
    with xr.open_dataset(next(OUT.glob("forecast_*.nc"))) as f:
        lat, lon = np.asarray(f.latitude.values, float), power.to_180(f.longitude.values)
    farms, cells, G = power.farm_cells(lat, lon, "BE")
    mw, cap = G.sum(0), farms.capacity_mw.sum()

    rows = []
    for label, folder in (("HyghWind (Huber, paper)", hw_dir), ("MSE, half weather weight", OUT)):
        m = cases.merge(direct(folder, cells, mw), on=["init", "lead_h"], how="inner")
        e = (m.pred - m.obs_MW).abs() / cap * 100
        rows.append({"run": label, "n": len(m), "all": e.mean(),
                     "bias_MW": (m.pred - m.obs_MW).mean(), **e.groupby(m.regime).mean().to_dict()})
        if label.startswith("HyghWind"):
            print(f"\nHyghWind recomputed vs the cases file: max difference "
                  f"{(m.pred - m.HyghWind).abs().max():.2f} MW")
    res = pd.DataFrame(rows)[["run", "n", "all", "0-4.5", "4.5-8", "8-12", "12+", "bias_MW"]]

    # 3. weather against HyghWind
    print(f"\n{'=' * 30} weather: MSE run vs HyghWind (negative = MSE run better)\n", flush=True)
    scorecard.HERE = HERE
    sys.argv = ["scorecard.py", str(OUT), "HyghWind"]
    scorecard.main()

    print(f"\n\n{'=' * 30} RESULT: power MAE in % of {cap:.0f} MW, same cases as Table 3")
    print(res.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    print("\nHyghWind must be 5.46 with n = 34964; seed spread is about 0.1-0.2 pp"
          "\n(the earlier MSE run at FULL weather weight gave 5.63)")
    res.to_csv(HERE / "result.csv", index=False, float_format="%.4f")


if __name__ == "__main__":
    main()
