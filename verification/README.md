# verification

## Choosing the epoch: `validate.py`

```bash
python verification/validate.py Wx25CF300NoForcing
python verification/validate.py Wx25CF300NoForcing RegularWeather     # several runs in one table and figure
```

Scores every fine-tune epoch on the 48 validation inits, producing any missing forecasts first.
All epochs see the same inits, so the comparison is paired. Over leads +3 … +36 h:

| column | what |
|---|---|
| BE power % | MAE of the Belgian total (forecast capacityfactor × cell capacity, summed over the Belgian farm cells) vs observed, % of 2261 MW |
| +21h % | the same over leads ≥ 21 h, where rollout pays |
| BE ws100 | MAE of ws100 at the Belgian farm cells vs CERRA, m/s |
| z_500 … ws100 | RMSE over all 72 668 inner cells vs CERRA |

RegularWeather has no power output, so its power columns are empty. Feb–Jul is a lower-wind
half-year: use these numbers to rank epochs and runs, not as levels comparable to the test year.
Choose the test epoch here, never on the test year.

## Test-year weather: `scorecard.py`

```bash
python verification/scorecard.py RegularWeather                  # absolute RMSE
python verification/scorecard.py Wx25CF300NoForcing RegularWeather        # skill of the first vs the last
```

RMSE against CERRA for every weather variable (z, t, u, v, q on 9 levels; t2m, msl, ws10, ws100,
mcc) at every lead +3 … +36 h, over two regions: the **whole domain** (all 72 668 inner cells,
the model's weather skill) and the **BE farm cells** (the weather where the power is made). It
reads `inference/<run>/test/<epoch>/` and, with several runs, scores only the inits all of them
have, so the comparison is paired.

With one run it plots RMSE against lead for ten key variables. With several it draws the
GraphCast-style skill heatmap, `RMSE_run / RMSE_reference − 1` (negative = run better, colour
clipped at ±10 %, true values written in the cells), the last-named run being the reference.

## Test-year power: `power.py`

```bash
python verification/power.py
```

The Belgian total from every method on one paired sample (common inits; a case counts only when
every Belgian farm reports), MAE (% of 2261 MW), RMSE, bias, σ-ratio and correlation pooled over
+3 … +33 h and +3 … +36 h, plus MAE per lead and one PNG. Methods are set at the top:

- **direct**: a run's own capacityfactor head (Wx25CF300NoForcing);
- **measured curve**: each farm's IEC method-of-bins curve, fitted on CERRA wind vs observed power
  over 2020-01 … 2024-01, applied to a run's forecast ws100 (RegularWeather);
- **power transformer**: every variant in `powertransformer/train.py` whose output exists.

Everything is end-labelled: the curve is read at the window-mean wind ½[ws(t−3 h) + ws(t)].

`EXCLUDE = ["Northwester2"]` drops farms from the total; cell methods keep cf × the remaining
farms' capacity per cell. Use it to check a ranking survives without a derated farm.

## Farm availability: `availability.py`

```bash
python verification/availability.py
```

Per Belgian farm, output above rated wind (from its own measured curve, ≥ 11 m/s) as a fraction
of its plateau, in the curve-fit window vs the test year, against CERRA truth wind. A drop means
the farm underproduced in the test year for reasons no forecast sees (outage, derate,
curtailment); in WindAI this found Northwester 2 at 0.81 of plateau in the test year vs 0.98
before. Saves `availability_BE.png`, the monthly median per farm.

## Local or domain-wide: `biasring.py`

```bash
python verification/biasring.py                            # Wx25CF300NoForcing vs RegularWeather
python verification/biasring.py <run> <reference>
```

Bias, RMSE and centred RMSE of ws100, ws10, u/v at 1000 hPa, msl and t2m, grouped by distance
from the nearest Belgian farm cell: the 15 farm cells, ≤ 10 km, 10–20, 20–50, 50–100, 100–200 km, > 200 km
(UK farm cells left out — they are trained too). The figure plots the run's bias minus the
reference's per group: a step at the farm cells means a local change where power is trained, a
decay with distance means it spreads through the model.

Two splits at the farms follow. Per CERRA wind direction (`_sectors.png`): the change in the
1000 hPa wind along and across the flow, and in ws100. Upstream vs downstream (`_sides.png`):
cells within 100 km are classed per case as downstream, lateral or upstream of their nearest
farm cell by the CERRA wind at the farms; a wake lowers the wind downstream, not upstream.
`SIDE_WS` restricts this to a farm-mean wind-speed range, e.g. `(4, 12)` where power responds.

## Data for your own figures

Set `SAVE_DATA = True` at the top of `power.py`, `scorecard.py` or `biasring.py` to also write the
numbers behind every figure as CSV to `verification/data/` (gitignored), e.g. for pgfplots
(`\addplot table [col sep=comma, x=lead_h, y=mae_pct]`) or plotting on a laptop:

| file | rows |
|---|---|
| `power_BE_cases.csv` | every (init, lead): observed and predicted Belgian total (MW) per method, `paired` flag, truth fleet ws100, regime |
| `power_BE_leads.csv` | per lead and method: MAE and RMSE (% of capacity), bias (MW), n |
| `power_BE_regimes.csv` | the same per wind regime |
| `scorecard_<runs>.csv` | RMSE per run, region, variable and lead |
| `biasring_<run>_<ref>.csv` | bias, RMSE and centred RMSE per run, distance group, variable and lead |
| `biasring_<run>_<ref>_sectors.csv` | the per-direction wind change at the farm cells |
| `biasring_<run>_<ref>_sides.csv` | the ws100/ws10 change per distance band, downstream / lateral / upstream |

The cases file lets you recompute any score, or bootstrap confidence intervals, locally.
