# verification

## Choosing the epoch: `validate.py`

```bash
python verification/validate.py Wx25CF300
python verification/validate.py Wx25CF300 RegularWeather     # several runs in one table and figure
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
python verification/scorecard.py Wx25CF300 RegularWeather        # skill of the first vs the last
```

RMSE against CERRA for every weather variable (z, t, u, v, q on 9 levels; t2m, msl, ws10, ws100,
mcc) at every lead +3 … +36 h, over two regions: the **whole domain** (all 72 668 inner cells,
the model's weather skill) and the **BE farm cells** (the weather where the power is made). It
reads `inference/<run>/test/<epoch>/` and, with several runs, scores only the inits all of them
have, so the comparison is paired.

With one run it plots RMSE against lead for ten key variables. With several it draws the
GraphCast-style skill heatmap, `RMSE_run / RMSE_reference − 1` (negative = run better, colour
clipped at ±10 %, true values written in the cells), the last-named run being the reference.
