#!/usr/bin/env python3
"""Train the power transformer: a learned power curve, CERRA wind -> observed capacity factor, per cell.

    python powertransformer/train.py            # the base model
    python powertransformer/train.py wide       # an ablation variant, see VARIANTS

Reads powertransformer/cerra_cells_BE.nc, writes powertransformer/checkpoints/<variant>.pt
(weights, standardisation stats, cell geometry -- everything apply.py needs).

VARIANTS is a small ablation around the base: half and double the channels, twice the blocks,
and the base on another seed -- the last says how far a score moves with nothing changed, the
yardstick for the other three. narrow16/narrow8 continue the trend down from narrow (32), and
narrow_seed1 is narrow's own seed yardstick.

The window holds leads 0 .. +36 h; the target at lead 0 is masked, since the end-labelled power
at the init needs wind from before it. Only +3 .. +36 h are trained and predicted.

Port of WindPowerTransformer's CERRA_mae_norated run: Loader.loader_prepare with norated.py's
static features, Train_mae.py's loop. A sample is one (init, cell) window of 12 leads; one model
is shared by all cells, which differ only through the two static features. ws100/ws10 and the
static features are standardised with train-split stats; gaps in the inputs are filled along
the lead axis; the loss is MAE over finite targets only. Best validation epoch is kept.
"""

import random
import sys
from pathlib import Path

import numpy as np
import torch
import xarray as xr
from torch.utils.data import DataLoader, Dataset

from model import TemporalTransformer

WIND = ["ws100", "ws10", "wdir100_cos", "wdir100_sin", "wdir10_cos", "wdir10_sin"]
STANDARDIZE = ["ws100", "ws10"]
STATIC = ["cap_cell", "turbinecount"]
BASE = dict(model_dim=64, n_heads=4, num_layers=2, mlp_mult=4, dropout=0.1)
VARIANTS = {
    "base": (BASE, 0),
    "narrow": ({**BASE, "model_dim": 32}, 0),
    "wide": ({**BASE, "model_dim": 128}, 0),
    "deep": ({**BASE, "num_layers": 4}, 0),
    "seed1": (BASE, 1),
    "narrow16": ({**BASE, "model_dim": 16}, 0),
    "narrow8": ({**BASE, "model_dim": 8, "n_heads": 2}, 0),
    "narrow_seed1": ({**BASE, "model_dim": 32}, 1),
}
BATCH = 64
EPOCHS = 40
LR = 3e-4
WEIGHT_DECAY = 1e-4
PATIENCE = 6

HERE = Path(__file__).resolve().parent
DATA = HERE / "cerra_cells_BE.nc"


def ckpt_path(variant):
    return HERE / "checkpoints" / f"{variant}.pt"


def fill_leads(x):
    out = x.copy()
    t = np.arange(x.shape[0])
    for f in range(x.shape[1]):
        m = np.isfinite(x[:, f])
        if not m.any():
            out[:, f] = 0.0
        elif not m.all():
            out[~m, f] = np.interp(t[~m], t[m], x[m, f])
    return out


def features(wind, static, stats):
    """wind (N, L, C, 6), static (C, 2) -> standardised (N, L, C, 8), gaps filled along leads."""
    wind = wind.astype(np.float32).copy()
    for v in STANDARDIZE:
        j = WIND.index(v)
        wind[..., j] = (wind[..., j] - stats[v][0]) / stats[v][1]
    st = np.stack([(static[:, j] - stats[v][0]) / stats[v][1] for j, v in enumerate(STATIC)], 1)
    N, L, C, _ = wind.shape
    X = np.concatenate([wind, np.broadcast_to(st[None, None], (N, L, C, len(STATIC)))], -1)
    bad = ~np.isfinite(X).all((1, 3))
    for i, c in zip(*np.nonzero(bad)):
        X[i, :, c] = fill_leads(X[i, :, c])
    return X.astype(np.float32)


class Windows(Dataset):
    def __init__(self, X, y, inits):
        self.X, self.y = X, y
        self.index = [(i, c) for i in inits for c in range(X.shape[2]) if np.isfinite(y[i, :, c]).any()]

    def __len__(self):
        return len(self.index)

    def __getitem__(self, k):
        i, c = self.index[k]
        y = self.y[i, :, c]
        m = np.isfinite(y)
        return (torch.from_numpy(self.X[i, :, c]),
                torch.from_numpy(np.where(m, y, 0.0).astype(np.float32)), torch.from_numpy(m))


def masked_mae(pred, y, m):
    m = m.to(pred.dtype)
    return ((pred - y).abs() * m).sum() / m.sum().clamp_min(1.0)


def run_epoch(model, loader, device, opt=None):
    model.train(opt is not None)
    losses = []
    with torch.set_grad_enabled(opt is not None):
        for x, y, m in loader:
            loss = masked_mae(model(x.to(device)), y.to(device), m.to(device))
            if opt is not None:
                opt.zero_grad()
                loss.backward()
                opt.step()
            losses.append(loss.item())
    return float(np.mean(losses))


def main():
    variant = sys.argv[1] if len(sys.argv) > 1 else "base"
    if variant not in VARIANTS:
        raise SystemExit(f"unknown variant {variant!r}; choose from {list(VARIANTS)}")
    model_cfg, seed = VARIANTS[variant]
    ckpt = ckpt_path(variant)
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    ds = xr.open_dataset(DATA)
    wind = np.stack([ds[v].values for v in WIND], -1)
    y = ds["cf_obs"].values.astype(np.float32)
    y[:, ds["lead_time"].values == 0, :] = np.nan
    static = np.stack([ds[v].values for v in STATIC], 1)
    split = ds["split"].values.astype(str)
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
    print(f"{DATA.name}: {X.shape[0]} inits x {X.shape[1]} leads x {X.shape[2]} cells, "
          f"{X.shape[3]} inputs | windows train {len(sets['train'])} val {len(sets['val'])}")
    load = {"train": DataLoader(sets["train"], BATCH, shuffle=True, num_workers=4),
            "val": DataLoader(sets["val"], BATCH, shuffle=False, num_workers=2)}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TemporalTransformer(input_dim=X.shape[3], **model_cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    print(f"variant {variant}: {model_cfg}, seed {seed}, "
          f"{sum(p.numel() for p in model.parameters()) / 1e3:.0f}k params on {device}\n")

    ckpt.parent.mkdir(exist_ok=True)
    best, wait = np.inf, 0
    for epoch in range(1, EPOCHS + 1):
        tl = run_epoch(model, load["train"], device, opt)
        vl = run_epoch(model, load["val"], device)
        mark = ""
        if vl < best:
            best, wait, mark = vl, 0, "  saved"
            torch.save({"state_dict": model.state_dict(), "model": model_cfg, "input_dim": X.shape[3],
                        "variant": variant, "seed": seed,
                        "wind": WIND, "static": STATIC, "stats": stats, "epoch": epoch,
                        "grid_index": ds["grid_index"].values, "cell_lat": ds["cell_lat"].values,
                        "cell_lon": ds["cell_lon"].values, "cap_cell": ds["cap_cell"].values,
                        "turbinecount": ds["turbinecount"].values, "leads": ds["lead_time"].values}, ckpt)
        else:
            wait += 1
        print(f"epoch {epoch:2d}  train MAE {tl:.4f}  val MAE {vl:.4f}{mark}", flush=True)
        if wait >= PATIENCE:
            print(f"early stop: no improvement for {PATIENCE} epochs")
            break
    print(f"\nbest val MAE {best:.4f} -> {ckpt.relative_to(HERE.parent)}")


if __name__ == "__main__":
    main()
