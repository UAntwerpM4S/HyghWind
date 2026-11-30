#!/usr/bin/env python3
"""Does the power transformer gain from the UK farms, as HyghWind does? Same model, trained on BE + UK cells.

    python powertransformer/withuk/withuk.py build
    python powertransformer/withuk/withuk.py train narrow
    python powertransformer/withuk/withuk.py apply RegularWeather narrow
    python powertransformer/withuk/withuk.py apply Wx25CF300NoForcing narrow

HyghWind is trained on the Belgian AND the UK farm cells, the transformer of the paper on the 15 Belgian
cells only. This trains the same transformer on every farm cell (15 BE + 174 UK) and scores it on
Belgium, as before. powertransformer/train.py and apply.py run unchanged; only where they read and
write is redirected here.

build   CERRA wind and the observed capacity factor at all farm cells, the same inits, leads, splits
        and targets as build_cerra_cells.py. The UK cells only enter the TRAIN split: their validation
        targets are blanked, so early stopping uses the Belgian cells exactly as the base model does.
        Checks that the Belgian part equals powertransformer/cerra_cells_BE.nc.
train   train.py on that set -> withuk/checkpoints/<variant>.pt (standardisation statistics now
        include the UK cells).
apply   restricts the checkpoint to the 15 Belgian cells (the model is shared by all cells, so only
        the cell geometry and static features change) -> withuk/checkpoints_BE/<variant>.pt, then
        apply.py on a run's test forecasts -> withuk/output/<run>-<epoch>-<variant>.nc

Compare the printed MAE with `python powertransformer/apply.py <run> narrow`, which prints the same
numbers for the Belgian-only model on the same forecasts. For Table 2's paired sample, add the output
to POWERTRANSFORMER in verification/power.py, e.g.
    "Transformer UK (RegularWeather wind)": "powertransformer/withuk/output/RegularWeather-e019-narrow.nc"
power.py accepts it: the leads and the Belgian cell capacities are the same.

Needs powertransformer/cerra_cells_BE.nc (build_cerra_cells.py). Everything this writes stays in this
folder: delete the folder to remove the experiment.
"""

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import xarray as xr
import zarr
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
PT = HERE.parent
ROOT = PT.parent
sys.path[:0] = [str(PT), str(ROOT)]
import apply  # noqa: E402
import build_cerra_cells as bcc  # noqa: E402
import paths  # noqa: E402
import train  # noqa: E402

DATA = HERE / "cerra_cells_BEUK.nc"
BASE = PT / "cerra_cells_BE.nc"

train.DATA = DATA
train.HERE = HERE          # train.ckpt_path -> withuk/checkpoints/<variant>.pt
apply.HERE = HERE          # apply.py output -> withuk/output/


def build():
    z = zarr.open(str(paths.locations()["cerra_power"]), mode="r")
    names = list(z.attrs["variables"])
    dates = pd.DatetimeIndex(z["dates"][:])
    lat, lon = np.asarray(z["latitudes"][:], float), bcc.to_180(z["longitudes"][:])

    farms = pd.read_csv(ROOT / "data" / "power" / "farms.csv")
    tt = pd.read_csv(ROOT / "data" / "power" / "turbines.csv")
    tt = tt[tt.farm.isin(farms.farm)]
    coslat = np.cos(np.radians(lat.mean()))                  # the same cell assignment as build_cerra_cells.py
    _, cell = cKDTree(np.c_[lon * coslat, lat]).query(
        np.c_[bcc.to_180(tt.longitude) * coslat, tt.latitude.to_numpy()], k=1)
    cells = np.unique(cell)
    region = np.array([tt.region.values[cell == c][0] for c in cells])
    if any(len(set(tt.region.values[cell == c])) > 1 for c in cells):
        raise SystemExit("a cell holds both BE and UK turbines")

    first, last = pd.Timestamp(bcc.SPLITS["train"][0]), pd.Timestamp(bcc.SPLITS["val"][1])
    inits = pd.date_range(first, last - pd.Timedelta(hours=int(bcc.LEADS[-1])), freq="3h")
    t0 = dates.get_loc(inits[0])
    t1 = dates.get_loc(inits[-1] + pd.Timedelta(hours=int(bcc.LEADS[-1]))) + 1
    vidx = [names.index(v) for v in bcc.WIND + ["capacityfactor"]]

    def read(a):
        b = min(a + bcc.BLOCK, t1)
        return a, z["data"].get_orthogonal_selection((slice(a, b), vidx, 0, cells))

    series = np.empty((t1 - t0, len(vidx), cells.size), np.float32)
    with ThreadPoolExecutor(bcc.THREADS) as pool:
        for a, block in pool.map(read, range(t0, t1, bcc.BLOCK)):
            series[a - t0:a - t0 + block.shape[0]] = block
            print(f"  read {dates[a]:%Y-%m-%d}", flush=True)

    static = z["data"].get_orthogonal_selection(
        (0, [names.index("capacity"), names.index("turbinecount")], 0, cells))
    rows = np.asarray([[dates.get_loc(i + pd.Timedelta(hours=int(h))) - t0 for h in bcc.LEADS] for i in inits])
    win = series[rows]                                       # (init, lead, var, cell)
    lo, hi = inits + pd.Timedelta(hours=int(bcc.LEADS[0])), inits + pd.Timedelta(hours=int(bcc.LEADS[-1]))
    split = np.full(inits.size, "unused", dtype="<U6")
    for s, (a, b) in bcc.SPLITS.items():
        split[(lo >= pd.Timestamp(a)) & (hi <= pd.Timestamp(b))] = s

    cf = win[:, :, -1].copy()
    uk = region == "UK"
    cf[np.ix_(split != "train", np.ones(cf.shape[1], bool), uk)] = np.nan   # UK cells: training only

    ds = xr.Dataset(
        {**{v: (("init", "lead_time", "cell"), win[:, :, j]) for j, v in enumerate(bcc.WIND)},
         "cf_obs": (("init", "lead_time", "cell"), cf),
         "cap_cell": ("cell", static[0].astype(np.float64)),
         "turbinecount": ("cell", static[1].astype(np.float64)),
         "split": ("init", split)},
        coords={"init": inits, "lead_time": bcc.LEADS, "cell": np.arange(cells.size),
                "cell_lat": ("cell", lat[cells]), "cell_lon": ("cell", lon[cells]),
                "grid_index": ("cell", cells), "region": ("cell", region)},
        attrs={"source": str(paths.locations()["cerra_power"]), "region": "BE+UK",
               "target": "capacityfactor of the dataset: end-labelled, mean over [t-3h, t); UK cells train split only"})

    base = xr.open_dataset(BASE)                             # the Belgian part must be the base training set
    be = np.isin(cells, base["grid_index"].values)
    assert np.array_equal(cells[be], base["grid_index"].values), "Belgian cells differ from cerra_cells_BE.nc"
    assert np.array_equal(ds["init"].values, base["init"].values), "inits differ from cerra_cells_BE.nc"
    for v in [*bcc.WIND, "cf_obs"]:
        assert np.allclose(ds[v].values[..., be], base[v].values, equal_nan=True), f"{v} differs on the BE cells"
    assert (region[be] == "BE").all() and (region[~be] == "UK").all()

    ds.to_netcdf(DATA)
    tr = split == "train"
    for reg in ("BE", "UK"):
        m = region == reg
        print(f"{reg}: {m.sum():3d} cells, {static[0][m].sum():8.1f} MW | train target finite "
              f"{np.isfinite(cf[tr][..., m]).mean():.3f} | val target finite {np.isfinite(cf[split == 'val'][..., m]).mean():.3f}")
    print(f"Belgian part identical to {BASE.name}\nwrote {DATA.relative_to(ROOT)}")


def be_checkpoint(variant):
    """The trained checkpoint restricted to the 15 Belgian cells, in cerra_cells_BE.nc's order."""
    ck = torch.load(train.ckpt_path(variant), map_location="cpu", weights_only=False)
    base = xr.open_dataset(BASE)["grid_index"].values
    keep = np.isin(ck["grid_index"], base)
    if not np.array_equal(ck["grid_index"][keep], base):
        raise SystemExit("checkpoint cells do not contain the Belgian cells of cerra_cells_BE.nc")
    for k in ("grid_index", "cell_lat", "cell_lon", "cap_cell", "turbinecount"):
        ck[k] = np.asarray(ck[k])[keep]
    out = HERE / "checkpoints_BE" / f"{variant}.pt"
    out.parent.mkdir(exist_ok=True)
    torch.save(ck, out)
    print(f"{train.ckpt_path(variant).relative_to(ROOT)} -> {out.relative_to(ROOT)}: "
          f"{keep.sum()} Belgian cells, {ck['cap_cell'].sum():.1f} MW")
    return out


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in ("build", "train", "apply"):
        raise SystemExit(__doc__)
    cmd, sys.argv = sys.argv[1], [sys.argv[0], *sys.argv[2:]]
    if cmd == "build":
        build()
    elif cmd == "train":
        train.main()
    else:
        variant = sys.argv[2] if len(sys.argv) == 3 else "base"
        path = be_checkpoint(variant)
        apply.ckpt_path = lambda v: path
        apply.main()


if __name__ == "__main__":
    main()
