# inference

`forecast.py` runs one checkpoint over a fixed set of inits and writes
`inference/<run>/<period>/<tag>/forecast_<init>.nc` (gitignored). Lead time 37 h: steps +3 h … +36 h.

```bash
python inference/forecast.py <inference checkpoint> validation   # 48 inits, 2024-02-01 … 2024-07-30 09h
python inference/forecast.py <inference checkpoint> test         # every 3 h, 2024-08-01 … 2025-07-31 09h
```

Use the `inference-…ckpt` files; the others are training state. `<run>` and `<tag>` come from the
checkpoint's path and name, e.g. `training/HyghWind/finetune/checkpoint/<id>/inference-anemoi-by_epoch-epoch_019-step_020000.ckpt`
→ `inference/HyghWind/test/e019/`. Existing files are skipped, so a re-run retries only what failed.

Before running, the checkpoint is checked:

- it must carry the supporting arrays anemoi-inference reads (latitudes, cutout mask, …);
- `dataset.variables_metadata` must be empty. A freshly trained checkpoint fails with
  `KeyError: 'latitudes'` otherwise, so it is cleared in place if needed (metadata only, the
  weights are untouched). The script prints which of the two it found.

Then one probe forecast runs; if it fails, the full traceback is printed (anemoi's last traceback
is often a second error raised while handling the first). The probe must contain `ws100`, and
`capacityfactor` when the model predicts it. The rest run in parallel, `N_GPUS × WORKERS_PER_GPU`
processes each pinned to one GPU.

One thing the script handles that is easy to get wrong by hand:

- **Output goes through `extract_lam`.** `extract_mask` writes the right grid but silently drops
  the diagnostic `capacityfactor`.
