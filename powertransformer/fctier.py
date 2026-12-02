#!/usr/bin/env python3
"""The power transformer trained on RegularWeather's out-of-sample FORECAST wind (paper, Section 4.1).

    python powertransformer/fctier.py              # INPUT = "forecast"
    python powertransformer/fctier.py cerra        # control: CERRA analysis wind, same inits and splits

Is HyghWind's gain the integration, or training on forecasts? With "cerra" the same model is
trained on CERRA wind at exactly the same valid times, so only the input differs. The test year is split by init
(whole 36 h window inside a split): train on the forecasts of SPLITS["train"], early-stop on
"val", score on "test". The weather model never saw any of it. Target: the dataset's end-labelled
cell capacity factor, as for the CERRA-trained transformer. Same narrow model and loop as train.py.

Scores the BE total on the test inits against every method in verification/data/power_BE_cases.csv
(run verification/power.py with SAVE_DATA = True first), on the cases all of them share. Writes nothing.
"""

import random
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import xarray as xr
import zarr
from scipy.spatial import cKDTree
from torch.utils.data import DataLoader

from apply import forecast_dir, read_wind, to_180
from model import TemporalTransformer
from train import (BATCH, EPOCHS, LR, PATIENCE, STANDARDIZE, STATIC, VARIANTS, WEIGHT_DECAY, WIND,
                   Windows, features, run_epoch)

RUN = "RegularWeather"
VARIANT = "narrow"
SPLITS = {"train": ("2024-08-01 00:00", "2025-01-31 21:00"),
          "val": ("2025-02-01 00:00", "2025-03-31 21:00"),
          "test": ("2025-04-01 00:00", "2025-07-31 21:00")}       # valid-time windows
SHOW_LEADS = [3, 12, 24, 36]
N_WORKERS = 8

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
import paths  # noqa: E402

CELLS = HERE / "cerra_cells_BE.nc"
CASES = ROOT / "verification" / "data" / "power_BE_cases.csv"
META = ["init", "lead_h", "valid_time", "paired", "obs_MW", "fleet_ws100", "regime"]


def main():
    INPUT = sys.argv[1] if len(sys.argv) > 1 else "forecast"
    assert INPUT in ("forecast", "cerra"), INPUT
    model_cfg, seed = VARIANTS[VARIANT]
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    geo = xr.open_dataset(CELLS)
    leads = geo["lead_time"].values
    static = np.stack([geo[v].values for v in STATIC], 1)
    cap_cell = geo["cap_cell"].values

    label, folder = forecast_dir(RUN)
    files = sorted(folder.glob("forecast_*.nc"))
    inits = pd.DatetimeIndex([pd.to_datetime(p.name[9:23], format="%Y%m%d%H%M%S") for p in files])
    with xr.open_dataset(files[0]) as f:
        flat, flon = np.asarray(f.latitude.values, float), to_180(f.longitude.values)
    dist, fcells = cKDTree(np.c_[flon, flat]).query(np.c_[to_180(geo["cell_lon"].values), geo["cell_lat"].values], k=1)
    assert dist.max() < 1e-4, "cells not on the forecast grid"
    z = zarr.open(str(paths.locations()["cerra_power"]), mode="r")
    names = list(z.attrs["variables"])
    dates = pd.DatetimeIndex(z["dates"][:])
    t0 = dates.get_loc(inits[0])
    series = z["data"].get_orthogonal_selection(
        (slice(t0, len(dates)), [names.index(v) for v in WIND + ["capacityfactor"]], 0, geo["grid_index"].values))
    valid = (inits.values[:, None] + (leads.astype("int64") * 3_600_000_000_000).astype("timedelta64[ns]")).ravel()
    rows = dates.get_indexer(valid).reshape(len(inits), len(leads))
    win = np.where((rows >= 0)[..., None, None], series[np.maximum(rows - t0, 0)], np.nan)   # (init, lead, var, cell)
    y = win[:, :, -1].astype(np.float32)
    y[:, leads == 0, :] = np.nan
    print(f"{label}: {len(files)} forecasts, reading wind at {len(fcells)} cells ...", flush=True)
    with Pool(N_WORKERS) as pool:
        wind = np.stack(pool.map(read_wind, [(p, t, fcells, WIND, leads) for p, t in zip(files, inits)]))

    lo, hi = inits, inits + pd.Timedelta(hours=int(leads[-1]))
    split = np.full(inits.size, "unused", dtype="<U6")
    for s, (a, b) in SPLITS.items():
        split[(lo >= pd.Timestamp(a)) & (hi <= pd.Timestamp(b))] = s
    if INPUT == "cerra":                                 # train/val on CERRA wind, test on the forecasts
        fit = np.isin(split, ["train", "val"])
        wind[fit] = win[fit][:, :, :-1].transpose(0, 1, 3, 2)
        print(f"train/val inits use CERRA analysis wind; test inits use {label} forecast wind")
    tr = split == "train"
    stats = {}
    for v in STANDARDIZE:
        x = wind[tr][..., WIND.index(v)]
        x = x[np.isfinite(x)]
        stats[v] = (float(x.mean()), max(float(x.std()), 1e-6))
    for j, v in enumerate(STATIC):
        stats[v] = (float(static[:, j].mean()), max(float(static[:, j].std()), 1e-6))
    X = features(wind, static, stats)

    sets = {s: Windows(X, y, np.nonzero(split == s)[0]) for s in ("train", "val")}
    print(f"inits: " + ", ".join(f"{s} {(split == s).sum()}" for s in (*SPLITS, "unused"))
          + f" | windows train {len(sets['train'])} val {len(sets['val'])}")
    load = {"train": DataLoader(sets["train"], BATCH, shuffle=True, num_workers=4),
            "val": DataLoader(sets["val"], BATCH, shuffle=False, num_workers=2)}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TemporalTransformer(input_dim=X.shape[3], **model_cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    best, wait, state = np.inf, 0, None
    for epoch in range(1, EPOCHS + 1):
        tl, vl = run_epoch(model, load["train"], device, opt), run_epoch(model, load["val"], device)
        if vl < best:
            best, wait, state = vl, 0, {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
        print(f"epoch {epoch:2d}  train MAE {tl:.4f}  val MAE {vl:.4f}{'  best' if wait == 0 else ''}", flush=True)
        if wait >= PATIENCE:
            break
    model.load_state_dict(state)
    model.eval()

    te = np.nonzero(split == "test")[0]
    N, L, C, Fi = X[te].shape
    xt = torch.from_numpy(X[te].transpose(0, 2, 1, 3).reshape(N * C, L, Fi).copy()).to(device)
    with torch.no_grad():
        pred = torch.cat([model(xt[s:s + 8192]) for s in range(0, len(xt), 8192)]).cpu().numpy()
    keep = leads > 0
    total = np.clip(pred.reshape(N, C, L).transpose(0, 2, 1), 0, 1)[:, keep] @ cap_cell
    mine = pd.DataFrame({"init": np.repeat(inits[te], keep.sum()), "lead_h": np.tile(leads[keep], N),
                         f"Transformer ({INPUT}-trained, 6 months)": total.ravel()})

    cases = pd.read_csv(CASES, parse_dates=["init"])
    df = cases.merge(mine, on=["init", "lead_h"])
    methods = [c for c in df.columns if c not in META]
    df = df[df.paired & df[methods].notna().all(1) & df.obs_MW.notna()]
    cap = float(cap_cell.sum())
    print(f"\nBE total, test inits {inits[te][0]:%Y-%m-%d} .. {inits[te][-1]:%Y-%m-%d}, {df.init.nunique()} inits, "
          f"{len(df)} cases, MAE % of {cap:.0f} MW")
    regs = [r for r in ["0-4.5", "4.5-8", "8-12", "12+"] if r in set(df.regime)]
    w = max(map(len, methods))
    print(f"  {'method':{w}s}  {'all':>6s}" + "".join(f"{r:>8s}" for r in regs)
          + "".join(f"{f'+{h}h':>7s}" for h in SHOW_LEADS) + f"  {'bias MW':>8s}")
    print(f"  {'share of cases':{w}s}  {'':6s}" + "".join(f"{(df.regime == r).mean():8.1%}" for r in regs))
    for n in methods:
        e = df[n] - df.obs_MW
        print(f"  {n:{w}s}  {e.abs().mean() / cap * 100:6.2f}"
              + "".join(f"{e[df.regime == r].abs().mean() / cap * 100:8.2f}" for r in regs)
              + "".join(f"{e[df.lead_h == h].abs().mean() / cap * 100:7.2f}" for h in SHOW_LEADS)
              + f"  {e.mean():+8.1f}")


if __name__ == "__main__":
    main()
