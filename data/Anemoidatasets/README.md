# Anemoidatasets

Turns the gridded power target into anemoi datasets and joins it onto the weather. Each recipe
`NAME.yaml` here builds `NAME.zarr` here (gitignored).

| recipe | reads | builds |
|---|---|---|
| `poweronly_cerra.yaml` | `data/power/power_cerra_src.zarr` | power variables on the CERRA grid |
| `poweronly_era5.yaml` | `data/power/power_era5_src.zarr` | the same on the ERA5 grid |
| `cerra_power.yaml` | `cerra_weather` + `poweronly_cerra` | **inner dataset training reads** |
| `era5_power.yaml` | `era5_weather` + `poweronly_era5` | **outer dataset training reads** |
| `cerra_weather.yaml` | `cerra_xy_zarr` | weather only — rebuild from scratch, not run by default |
| `era5_weather.yaml` | `era5_xy_zarr` | weather only — rebuild from scratch, not run by default |

Both runs, Wx25CF300NoForcing and the RegularWeather control, read the same `cerra_power` /
`era5_power` pair; each drops the variables it does not use in its training config.

## Running

On the server, after `data/power/build_power.py`, from the repo root:

```bash
python data/Anemoidatasets/build.py               # the four recipes above, in order
python data/Anemoidatasets/build.py cerra_power   # or any one by name
```

Recipes name their inputs `"@key@"`; `build.py` fills them from `paths.yaml` and hands a resolved
copy to `anemoi-datasets create`. It refuses to overwrite an existing `.zarr` — delete it first.

After each build it checks the output against the weather dataset it must align with: identical
dates, identical grid **in the same order** (a reordered grid would make the join silently pair
the wrong cells), and, for the power datasets, `capacityfactor` at the middle date equal to the
source zarr cell for cell.

## The reused weather datasets

`cerra_weather` and `era5_weather` in `paths.yaml` are reused, not rebuilt. They were produced by
an earlier revision of `cerra_weather.yaml` / `era5_weather.yaml` and additionally contain four
power variables built from superseded farm metadata — `power`, `capacity`, `turbinecount`,
`turbinemask`. The joins drop whichever of those are present, and the model never sees them.
**Do not read `power` from those files.**

To rebuild them instead: `python data/Anemoidatasets/build.py cerra_weather era5_weather`, then
point `cerra_weather` / `era5_weather` at the new `.zarr` files in a `paths.local.yaml`. The
joins then find nothing to drop.
