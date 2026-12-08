# download

Fetches the raw inputs that are not redistributed with this repository.

| script | source | writes |
|---|---|---|
| `cerra.py` | CERRA, Copernicus Climate Data Store | monthly GRIB files in `raw_cerra` (`paths.yaml`) |
| `era5.py` | ERA5, Copernicus Climate Data Store | monthly GRIB files in `raw_era5` (`paths.yaml`) |
| `entsoe_be.py` | ENTSO-E Transparency Platform, Belgian offshore wind per production unit | `data/power/observations/be/` |

The UK power is not downloaded here: it is the Dryad dataset
[doi:10.5061/dryad.w6m905qzk](https://doi.org/10.5061/dryad.w6m905qzk), see `data/power/README.md`.

## Requirements

Neither client is in `environment/`; install them into it:

```bash
pip install cdsapi entsoe-py
```

- **CDS**: a Copernicus account, the API key in `~/.cdsapirc`
  (https://cds.climate.copernicus.eu/how-to-api), and the licences of the CERRA and ERA5 datasets
  accepted once on their CDS pages.
- **ENTSO-E**: a free Web API security token (https://transparency.entsoe.eu, account settings),
  saved as `token.txt` in the repo root. It is gitignored; never commit it.

## Running

```bash
python data/download/cerra.py        # 2015-01 .. 2025-07, three-hourly; the slowest step by far
python data/download/era5.py         # same period, 35-70 N, 25 W-25 E
python data/download/entsoe_be.py    # 2020-01 .. 2025-07
```

The two CDS scripts skip files that already exist, so an interrupted run can be restarted. Then
`data/zarr/` turns the GRIB files into the inputs of `data/Anemoidatasets/cerra_weather.yaml` and
`era5_weather.yaml`.
