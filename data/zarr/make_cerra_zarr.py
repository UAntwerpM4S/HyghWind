#!/usr/bin/env python3
"""Monthly CERRA GRIB files -> one zarr on the native Lambert (y, x) grid.

Reads the files data/download/cerra.py writes into `raw_cerra` and writes `cerra_xy_zarr` (paths.yaml),
which data/Anemoidatasets/cerra_weather.yaml turns into the anemoi dataset. The grid is cropped
to the (y, x) envelope of 46-60 N, 11 W-10 E.

Variables: t2m, mcc, msl, si10, wdir10 (single levels); z, t, u, v, r (pressure levels);
ws100, wdir100 (100 m); orog, lsm (static). The humidity conversion r -> q, the wind direction
sine/cosine and the unit changes happen in the recipe, not here.

Overwrites an existing output. Months with a missing GRIB file are skipped with a warning.
    python data/zarr/make_cerra_zarr.py
"""

import glob
import os
import shutil
import sys
from pathlib import Path

import cfgrib
import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import paths  # noqa: E402

CFG = paths.load()
RAW_DIR = CFG["raw_cerra"]
OUT_ZARR = CFG["cerra_xy_zarr"]

START = "2015-01-01T00:00:00"
END = "2025-07-31T21:00:00"
LAT_MIN, LAT_MAX = 46, 60
LON_MIN, LON_MAX = -11, 10

T_CHUNK, Y_CHUNK, X_CHUNK, LEV_CHUNK = 56, 128, 128, 1

xr.set_options(use_new_combine_kwarg_defaults=True)


def open_grib(path: Path):
    """cfgrib without sidecar .idx files (avoids truncated-index errors on shared file systems)."""
    try:
        return cfgrib.open_datasets(str(path), indexpath="")
    except EOFError:
        for idx in glob.glob(str(path) + ".*.idx"):
            try:
                os.remove(idx)
            except OSError:
                pass
        return cfgrib.open_datasets(str(path), indexpath="")


def clean(da: xr.DataArray) -> xr.DataArray:
    drop = ["valid_time", "surface", "meanSea", "number", "heightAboveGround", "entireAtmosphere", "step"]
    return da.drop_vars([c for c in drop if c in da.coords])


def lon_to_180(lon):
    return ((np.asarray(lon) + 180.0) % 360.0) - 180.0


def crop(ds: xr.Dataset) -> xr.Dataset:
    """Smallest (y, x) rectangle containing every cell inside the lat/lon box."""
    lon180 = xr.apply_ufunc(lon_to_180, ds["longitude"])
    m = (ds["latitude"] >= LAT_MIN) & (ds["latitude"] <= LAT_MAX) & (lon180 >= LON_MIN) & (lon180 <= LON_MAX)
    yy, xx = np.where(m.values)
    if yy.size == 0:
        raise ValueError("crop box contains no grid points")
    return ds.isel(y=slice(int(yy.min()), int(yy.max()) + 1), x=slice(int(xx.min()), int(xx.max()) + 1))


def open_month(single_p: Path, pres_p: Path, hgt_p: Path, static_ds: xr.Dataset) -> xr.Dataset:
    v = {}
    sets_s = open_grib(single_p)
    for name in ["t2m", "mcc", "msl"]:
        v[name] = clean(next(ds[name] for ds in sets_s if name in ds))
    w10 = next(ds for ds in sets_s if "si10" in ds)
    v["si10"] = clean(w10["si10"])
    v["wdir10"] = clean(w10["wdir10"])

    ds_p = open_grib(pres_p)[0].rename({"isobaricInhPa": "level"})
    for name in ["z", "t", "u", "v", "r"]:
        v[name] = clean(ds_p[name])

    h = open_grib(hgt_p)[0].sel(heightAboveGround=100.0)
    v["ws100"] = clean(h["ws"])
    v["wdir100"] = clean(h["wdir"])

    v["orog"] = clean(static_ds["orog"])
    v["lsm"] = clean(static_ds["lsm"])
    return xr.Dataset(v)


def encoding(ds: xr.Dataset) -> dict:
    chunks = {
        ("time", "level", "y", "x"): (T_CHUNK, LEV_CHUNK, Y_CHUNK, X_CHUNK),
        ("time", "y", "x"): (T_CHUNK, Y_CHUNK, X_CHUNK),
        ("level", "y", "x"): (LEV_CHUNK, Y_CHUNK, X_CHUNK),
        ("y", "x"): (Y_CHUNK, X_CHUNK),
    }
    return {n: {"dtype": "float32", **({"chunks": chunks[ds[n].dims]} if ds[n].dims in chunks else {})}
            for n in ds.data_vars}


def main():
    start, end = pd.Timestamp(START), pd.Timestamp(END)
    print(f"CERRA {START} -> {END}\n  from {RAW_DIR}\n  to   {OUT_ZARR}")
    static_ds = open_grib(RAW_DIR / "cerra_static.grib")[0]
    if OUT_ZARR.exists():
        shutil.rmtree(OUT_ZARR)

    first = True
    for t in pd.date_range(start, end, freq="MS"):
        y, m = t.year, t.month
        files = [RAW_DIR / f"cerra_{kind}_{y:04d}_{m:02d}.grib" for kind in ("single", "pressure", "height")]
        missing = [p.name for p in files if not p.exists()]
        if missing:
            print(f"[WARN] {y}-{m:02d}: missing {', '.join(missing)}, skipping month")
            continue
        print(f"{y}-{m:02d}")

        ds = open_month(*files, static_ds).sortby("time").sel(time=slice(start, end))
        if ds.sizes.get("time", 0) == 0:
            continue
        ds = crop(ds)
        ds = ds.assign_coords(longitude=xr.apply_ufunc(lon_to_180, ds.longitude))

        if first:
            ds.to_zarr(OUT_ZARR, mode="w", consolidated=True, encoding=encoding(ds))
            first = False
        else:
            ds.to_zarr(OUT_ZARR, mode="a", append_dim="time", consolidated=True)
    print("done")


if __name__ == "__main__":
    main()
