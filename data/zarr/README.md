# zarr

Turns the monthly GRIB files from `data/download/` into one zarr per dataset, the input of the weather
recipes in `data/Anemoidatasets/`.

| script | reads | writes | grid |
|---|---|---|---|
| `make_cerra_zarr.py` | `raw_cerra` | `cerra_xy_zarr` | native Lambert (y, x), cropped to the envelope of 46-60 N, 11 W-10 E |
| `make_era5_zarr.py` | `raw_era5` | `era5_xy_zarr` | regular lat/lon, 40-66 N, 17 W-16 E |

All four locations are keys in `paths.yaml`. Both scripts overwrite an existing output.

```bash
python data/zarr/make_cerra_zarr.py
python data/zarr/make_era5_zarr.py
python data/Anemoidatasets/build.py cerra_weather era5_weather
```

Unit conversions, the r -> q humidity conversion for CERRA, wind speed and direction for ERA5 and
the sine/cosine encodings all happen in the recipes, not here.

The zarrs used for the paper were made by an earlier version of these scripts that also appended
four power variables (`power`, `capacity`, `turbinecount`, `turbinemask`). That step is removed
here. The weather recipes read only the variables they list, so either version gives the same
datasets.
