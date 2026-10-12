#!/usr/bin/env python3
"""Convert a run's test-year forecast wind to power with the power transformer; score the BE total.

    python powertransformer/apply.py RegularWeather                  # the base model
    python powertransformer/apply.py RegularWeather wide             # an ablation variant
    python powertransformer/apply.py /path/to/old/forecasts

A run name reads inference/<run>/test/<epoch>/; a folder path reads its forecast_*.nc. The 6 wind
variables are taken at the transformer's cells over leads 0 .. +36 h (the init included, as in
training), the model predicts each cell's capacity factor, the lead-0 output is dropped, and the
BE total over +3 .. +36 h is sum_cell cf x cell capacity.

Writes powertransformer/output/<label>-<variant>.nc (cf per init/lead/cell, BE total, observed total) and
prints BE MAE as % of capacity -- over leads +3..+33 h, the old reporting range, and +3..+36 h --
plus RMSE, bias and MAE per lead. Observations are end-labelled, like the forecast valid time.
"""

import hashlib
import re
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import xarray as xr
from scipy.spatial import cKDTree

from model import TemporalTransformer
from train import VARIANTS, ckpt_path, features

N_WORKERS = 8
REGION = "BE"

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def to_180(lon):
    return (np.asarray(lon, float) + 180.0) % 360.0 - 180.0


def forecast_dir(arg):
    if Path(arg).is_dir():
        d = Path(arg).resolve()
        return f"{d.parent.name}-{d.name}", d
    dirs = sorted((ROOT / "inference" / arg / "test").glob("e*"))
    if len(dirs) != 1:
        raise SystemExit(f"{arg}: expected one epoch folder in inference/{arg}/test, found {[d.name for d in dirs]}")
    return f"{arg}-{dirs[0].name}", dirs[0]


def read_wind(job):
    path, init, cells, wind, leads = job
    with xr.open_dataset(path) as f:
        pos = {pd.Timestamp(t): j for j, t in enumerate(f.time.values)}
        rows = [pos.get(init + pd.Timedelta(hours=int(h))) for h in leads]
        out = np.full((len(leads), len(cells), len(wind)), np.nan, np.float32)
        for k, v in enumerate(wind):
            a = f[v].values[:, cells]
            for i, r in enumerate(rows):
                if r is not None:
                    out[i, :, k] = a[r]
    return out


def main():
    if len(sys.argv) not in (2, 3):
        raise SystemExit(__doc__)
    variant = sys.argv[2] if len(sys.argv) == 3 else "base"
    if variant not in VARIANTS:
        raise SystemExit(f"unknown variant {variant!r}; choose from {list(VARIANTS)}")
    label, folder = forecast_dir(sys.argv[1])
    ckpt = ckpt_path(variant)
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    md5 = hashlib.md5(ckpt.read_bytes()).hexdigest()[:12]
    files = sorted(folder.glob("forecast_*.nc"))
    inits = pd.DatetimeIndex([pd.to_datetime(re.search(r"(\d{14})", p.name).group(1), format="%Y%m%d%H%M%S")
                              for p in files])
    leads = ck["leads"]

    with xr.open_dataset(files[0]) as f:
        flat, flon = np.asarray(f.latitude.values, float), to_180(f.longitude.values)
    dist, cells = cKDTree(np.c_[flon, flat]).query(np.c_[to_180(ck["cell_lon"]), ck["cell_lat"]], k=1)
    if dist.max() > 1e-4:
        raise SystemExit(f"transformer cells not on the forecast grid (max offset {dist.max():.2e} deg)")
    print(f"{label}: {len(files)} forecasts in {folder}\ncheckpoint {ckpt.name} (md5 {md5}, epoch {ck['epoch']}), "
          f"{len(cells)} cells, {ck['cap_cell'].sum():.1f} MW")

    with Pool(N_WORKERS) as pool:
        wind = np.stack(pool.map(read_wind, [(p, t, cells, ck["wind"], leads) for p, t in zip(files, inits)]))
    X = features(wind, np.stack([ck["cap_cell"], ck["turbinecount"]], 1), ck["stats"])

    model = TemporalTransformer(input_dim=ck["input_dim"], **ck["model"])
    model.load_state_dict(ck["state_dict"])
    model.eval()
    N, L, C, Fi = X.shape
    flat_x = torch.from_numpy(X.transpose(0, 2, 1, 3).reshape(N * C, L, Fi).copy())
    with torch.no_grad():
        pred = torch.cat([model(flat_x[s:s + 8192]) for s in range(0, len(flat_x), 8192)]).numpy()
    keep = leads > 0
    cf = np.clip(pred.reshape(N, C, L).transpose(0, 2, 1), 0, 1)[:, keep]
    leads, L = leads[keep], int(keep.sum())
    total = cf @ ck["cap_cell"]

    farms = pd.read_csv(ROOT / "data" / "power" / "farms.csv")
    names = farms[farms.region == REGION].farm
    cap = float(farms[farms.region == REGION].capacity_mw.sum())
    obs = pd.read_csv(ROOT / "data" / "power" / "power_obs.csv", index_col=0, parse_dates=True)
    obs.index = obs.index.tz_convert(None)
    obs_total = obs[names].sum(axis=1, min_count=len(names))
    valid = inits.values[:, None] + (np.asarray(leads, "int64") * 3_600_000_000_000).astype("timedelta64[ns]")[None]
    o = obs_total.reindex(pd.DatetimeIndex(valid.ravel())).to_numpy().reshape(N, L)

    err = total - o
    ok = np.isfinite(err)
    print(f"\n{REGION} total, {cap:.1f} MW, {ok.any(1).sum()} inits with observations")
    for name, sel in (("+3..+33 h", leads <= 33), ("+3..+36 h", leads <= 36)):
        e = err[:, sel][ok[:, sel]]
        print(f"  {name}: MAE {np.abs(e).mean() / cap * 100:5.2f} %   RMSE {np.sqrt((e ** 2).mean()):6.1f} MW   "
              f"bias {e.mean():+6.1f} MW   n={e.size}")
    per = [np.abs(err[:, k][ok[:, k]]).mean() / cap * 100 for k in range(L)]
    print("  MAE per lead (%): " + "  ".join(f"+{h}h {m:.2f}" for h, m in zip(leads, per)))

    out = HERE / "output" / f"{label}-{variant}.nc"
    out.parent.mkdir(exist_ok=True)
    xr.Dataset({"cf_pred": (("init", "lead_time", "cell"), cf.astype(np.float32)),
                "power_pred": (("init", "lead_time"), total.astype(np.float32)),
                "power_obs": (("init", "lead_time"), o.astype(np.float32)),
                "cap_cell": ("cell", ck["cap_cell"])},
               coords={"init": inits, "lead_time": leads, "cell": np.arange(C)},
               attrs={"forecasts": str(folder), "checkpoint": ckpt.name, "checkpoint_md5": md5,
                      "region": REGION}).to_netcdf(out)
    print(f"\nwrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
