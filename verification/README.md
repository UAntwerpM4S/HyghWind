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
