# power

Builds the gridded power target: observed farm output placed onto CERRA and ERA5 cells.

## What you must supply

Two categories, and they live in different places.

### Tracked — commit these to the repo

| path | what | where from |
|---|---|---|
| `data/power/boz_coordinates/*.csv` | Belgian turbine coordinates, one file per farm, `NAME,LONGITUDE,LATITUDE` | supplied by a colleague; no script generates them |
| `data/power/turbine_specs.csv` | turbine type → rotor diameter | hand-curated |
| `data/power/osm/UKWindfarms.geojson` | ~17k unnamed turbine points | overpass-turbo, query (1) in `osm/overpass_query.txt` |
| `data/power/osm/UKPolygoncoordinates.geojson` | named plant boundaries | overpass-turbo, query (2) |

These are inputs with no generator anywhere in the repo, so they are tracked by explicit
`.gitignore` negation. Add them locally, commit, push; the server gets them by pulling.

**The OSM exports must be re-run.** The previous ones were clipped at 56.5 N, which removed every
Scottish farm — not as a decision, but as an artefact of the bounding box. `osm/overpass_query.txt`
has the corrected queries.

### Untracked — put these on the machine that runs the build

| path | what | where from |
|---|---|---|
| `data/power/observations/uk/` | 31 half-hourly CSVs + `README.md` | Dryad [doi:10.5061/dryad.w6m905qzk](https://doi.org/10.5061/dryad.w6m905qzk), CC0 |
| `data/power/observations/be/` | per-unit Belgian generation, 3-hourly means, `BE_offshore_per_unit_3H_meanMW_<from>_to_<to>.csv` | ENTSO-E Transparency Platform, actual generation per production unit; `python data/download/entsoe_be.py` writes it |

~53 MB, immutable, and publicly downloadable, so it is referenced by DOI rather than committed.
Copy **all 31 files**, including the farms that end up excluded: the exclusion then lives in the
selection criteria where it can be read, instead of in which files happen to exist.

Attribution required by the source licence: *Contains BMRS data © Elexon Limited copyright and
database right.*

## Where things are written

Every script writes beside itself, into `data/power/`, and the outputs are gitignored by file type:
`coordinates/`, `farms.csv`, `turbines.csv`, `observations_3H.csv`, `power_obs.csv`,
`power_{cerra,era5}_src.zarr`. Nothing needs configuring.

`paths.yaml` lists only inputs that live outside the repo — the CERRA and ERA5 datasets. Those
are read by `build_power.py` and by the dataset recipes, and by nothing else. Override them per
machine with a gitignored `paths.local.yaml` if needed.

## OSM export, 2026-10-07

`data/power/osm/fetch.py` downloads both layers and writes GeoJSON. One command, no browser:

```bash
python data/power/osm/fetch.py && python data/power/osm/check_export.py
```

Current snapshot: **21,094 turbine points** (49.00–60.80 N, −7.99–4.00 E) and **112 plant
boundaries, 96 of them named**. 3,570 turbines and 7 named farms lie north of 56.5 N — the region
the previous export omitted entirely.

Aberdeen is mapped under its project name, **European Offshore Wind Deployment Centre**.

## Build order

Stages 1-4 need only the small inputs and run anywhere. Stage 5 needs the CERRA and ERA5
grids, so it runs **on the server** -- and stages 1-4 must be run there too, since their
outputs live in the working tree of whichever machine ran them.

```bash
python data/power/extract_turbines.py   # 1  OSM point-in-polygon -> per-farm coordinates
python data/power/farm_metadata.py      # 2  + Belgian coordinates -> farms.csv, turbines.csv
python data/power/aggregate_power.py    # 3  UK + BE observations -> observations_3H.csv
python data/power/build_power_obs.py    # 4  -> power_obs.csv, one column per farm
python tests/test_time_alignment.py     #    BE and UK on the same clock

python data/power/build_power.py        # 5  SERVER ONLY: -> power_{cerra,era5}_src.zarr
```

Stage 5 needs `cerra_weather` and `era5_weather` from `paths.yaml` to resolve. It fails
immediately and names the missing path if they do not.

## Source data defects found and handled

**BurboBank.csv repeats 2020-06-30 to 2021-01-01 verbatim**, 8,834 rows, which pads a gap
where **July-December 2021 is missing entirely**. Summing the duplicates would have doubled the
farm's power for six months, and using the block as-is would have presented 2020 H2 data as
2021 H2. `aggregate_power.py` drops exact duplicates and masks any 3-hour window with fewer
than six half-hours, leaving BurboBank 87.3% valid over its allowed period.

No other farm has duplicates. Incomplete windows elsewhere are negligible (Hywind Scotland 249,
Burbo Bank Extension 97, the rest fewer than 10).
