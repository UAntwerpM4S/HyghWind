# verification

Everything scored on the test year (2024-08 → 2025-07), from the final-epoch (e019) test forecasts in
`inference/<run>/test/e019/`. Each script writes its figure here and, with `SAVE_DATA = True` (the
default), the numbers behind it as CSV to `verification/data/` (gitignored); the paper figures are
drawn from those CSVs.

| script | paper |
|---|---|
| `power.py` | Table 2, Figs. 6 and 7 |
| `scorecard.py` | Fig. 8 |
| `biasring.py` | Fig. 9b |
| `wakecase.py SPEED` | Fig. 9a |
| `wakecase.py ALL` | Fig. 10 |
| `availability.py` | Appendix A |

## Test-year power: `power.py`

```bash
python verification/power.py
```

The Belgian total from every method on one paired sample (common inits; a case counts only when
every Belgian farm reports), MAE (% of 2261 MW), RMSE, bias, σ-ratio and correlation pooled over
+3 … +36 h, per lead, per wind regime (CERRA ws100 at the farms, capacity-weighted, window mean)
and per season. Methods are set at the top:

- **direct**: HyghWind's own capacity factor;
- **measured curve**: each farm's IEC method-of-bins curve, fitted on CERRA wind vs observed power
  over 2020-01 … 2024-01, applied to a run's forecast ws100 (RegularWeather and HyghWind);
- **power transformer**: `powertransformer/apply.py`'s output on each run's wind.

Everything is end-labelled: the curve is read at the window-mean wind ½[ws(t−3 h) + ws(t)].
`EXCLUDE = ["Northwester2"]` drops farms from the total; cell methods keep cf × the remaining
farms' capacity per cell. Use it to check a ranking survives without a derated farm.

## Test-year weather: `scorecard.py`

```bash
python verification/scorecard.py HyghWind RegularWeather        # skill of the first vs the last
python verification/scorecard.py HyghWindControl RegularWeather # the control: the loss change alone
```

RMSE against CERRA for every weather variable (z, t, u, v, q on 9 levels; t2m, msl, ws10, ws100,
mcc) at every lead +3 … +36 h, over two regions: the **whole domain** (all 72 668 inner cells) and
the **BE farm cells**. With several runs it scores only the inits all of them have and draws the
skill heatmap, `RMSE_run / RMSE_reference − 1` (negative = run better), the last run being the
reference.

## Local or domain-wide: `biasring.py`

```bash
python verification/biasring.py                            # HyghWind vs RegularWeather
python verification/biasring.py <run> <reference>
```

Bias, RMSE and centred RMSE of ws100, ws10, z_500 and t_850, grouped by distance from the nearest
Belgian farm cell: the 15 farm cells, ≤ 10 km, 10–20, 20–50, 50–100, 100–200 km, > 200 km (UK farm
cells left out — they are trained too). A step at the farm cells means a local change where power
is trained; a decay with distance means it spreads through the model.

## By wind direction and speed: `wakecase.py`

```bash
python verification/wakecase.py ALL      # per direction, maps around the farms
python verification/wakecase.py SPEED    # per direction and speed, at the farm cells
```

Every test-year case is sorted by the CERRA wind at its valid time, averaged over the 15 BE farm
cells: direction (8 sectors, from u/v at 1000 hPa) and speed (1 m/s bins of ws100). `ALL` maps
HyghWind − RegularWeather ws100 per direction, in % of RegularWeather's mean per cell and direction;
`SPEED` gives the farm-cell difference per direction and speed bin.

## Farm availability: `availability.py`

```bash
python verification/availability.py
```

Per Belgian farm, output above rated wind (from its own measured curve) as a fraction of its
plateau, in the curve-fit window vs the test year, against CERRA truth wind. A drop means the farm
underproduced for reasons no forecast sees (outage, derate, curtailment): Northwester 2 in the test
year. Saves `availability_BE.png`, the monthly median per farm.

## Data files

| file | rows |
|---|---|
| `power_BE_cases.csv` | every (init, lead): observed and predicted Belgian total (MW) per method, `paired` flag, truth fleet ws100, regime |
| `power_BE_leads.csv` | per lead and method: MAE and RMSE (% of capacity), bias (MW), n |
| `power_BE_regimes.csv` | the same per wind regime |
| `power_BE_seasons.csv` | the same per season |
| `scorecard_<runs>.csv` | RMSE per run, region, variable and lead |
| `biasring_<run>_<ref>.csv` | bias, RMSE and centred RMSE per run, distance group, variable and lead |
| `wakecase_<run>_<ref>_sectors.csv` | per direction and cell of the map box: RegularWeather's mean ws100, the difference in m/s and % |
| `wakecase_<run>_<ref>_speed.csv` | per speed bin and direction (and all directions): cases and the farm-cell difference |

The cases file lets you recompute any score, or bootstrap confidence intervals, locally.
