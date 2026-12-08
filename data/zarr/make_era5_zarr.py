#!/usr/bin/env python3
"""Monthly ERA5 GRIB files -> one zarr on the regular lat/lon grid.

Reads the files data/download/era5.py writes into `raw_era5` and writes `era5_xy_zarr` (paths.yaml),
which data/Anemoidatasets/era5_weather.yaml turns into the anemoi boundary dataset. The grid is
cropped to 40-66 N, 17 W-16 E, with longitudes in [-180, 180].

Variables: sp, msl, u10, v10, t2m, mcc, u100, v100 (single levels); z, t, u, v, q, r (pressure
levels); z_sfc, lsm (static). Wind speed and direction are derived in the recipe, not here.

Overwrites an existing output.
    python data/zarr/make_era5_zarr.py
"""

import shutil
import sys
from pathlib import Path

import cfgrib
import numpy as np
import xarray as xr
import zarr

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import paths  # noqa: E402

CFG = paths.load()
RAW_DIR = CFG["raw_era5"]
OUT_ZARR = CFG["era5_xy_zarr"]

FIRST, LAST = (2015, 1), (2025, 7)   # the period the dataset recipes cover
LAT_MIN, LAT_MAX = 40, 66
LON_MIN, LON_MAX = -17, 16

xr.set_options(use_new_combine_kwarg_defaults=True)


def lon_to_180(lon):
    return ((np.asarray(lon) + 180.0) % 360.0) - 180.0


def clean(da: xr.DataArray) -> xr.DataArray:
    for c in ["valid_time", "surface", "number", "step"]:
        if c in da.coords and c not in da.dims:
            da = da.reset_coords(c, drop=True)
    return da


def crop(ds: xr.Dataset) -> xr.Dataset:
    ds = ds.assign_coords(longitude=("longitude", lon_to_180(ds.longitude.values))).sortby("longitude")
    lat = slice(LAT_MAX, LAT_MIN) if ds.latitude[0] > ds.latitude[-1] else slice(LAT_MIN, LAT_MAX)
    return ds.sel(latitude=lat, longitude=slice(LON_MIN, LON_MAX))


def open_month(y: int, m: int, static_ds: xr.Dataset) -> xr.Dataset:
    single = cfgrib.open_datasets(str(RAW_DIR / f"era5_single_{y:04d}_{m:02d}.grib"))[0]
    pres = cfgrib.open_datasets(str(RAW_DIR / f"era5_pressure_{y:04d}_{m:02d}.grib"))[0]
    pres = pres.rename({"isobaricInhPa": "level"})

    ds = xr.Dataset({
        **{n: clean(single[n]) for n in ["sp", "msl", "u10", "v10", "t2m", "mcc", "u100", "v100"]},
        **{n: clean(pres[n]) for n in ["z", "t", "u", "v", "q", "r"]},
        "z_sfc": clean(static_ds["z"]),
        "lsm": clean(static_ds["lsm"]),
    })
    ds = crop(ds).sortby("time")
    return ds.drop_vars("step") if "step" in ds.coords else ds


def months():
    y, m = FIRST
    while (y, m) <= LAST:
        yield y, m
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)


def main():
    print(f"ERA5 {FIRST} -> {LAST}\n  from {RAW_DIR}\n  to   {OUT_ZARR}")
    static_ds = cfgrib.open_datasets(str(RAW_DIR / "era5_static.grib"))[0]
    if OUT_ZARR.exists():
        shutil.rmtree(OUT_ZARR)

    for i, (y, m) in enumerate(months()):
        print(f"{y}-{m:02d}")
        ds = open_month(y, m, static_ds)
        if i == 0:
            ds.to_zarr(str(OUT_ZARR), mode="w", consolidated=False)
        else:
            ds.to_zarr(str(OUT_ZARR), mode="a", append_dim="time", consolidated=False)
    zarr.consolidate_metadata(str(OUT_ZARR))
    print("done")


if __name__ == "__main__":
    main()
