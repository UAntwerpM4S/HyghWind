#!/usr/bin/env python3
"""Forecasts from one checkpoint over the validation or test inits.

    python3 inference/forecast.py <inference checkpoint> validation
    python3 inference/forecast.py <inference checkpoint> test

Writes inference/<run>/<period>/<tag>/forecast_<init>.nc: <run> is the training run the
checkpoint belongs to (<run>_pretrain for a pretrain checkpoint), <tag> its epoch (e017) or file name. Existing files are skipped, so a
re-run only fills in what is missing.

The checkpoint is checked first. It must carry the supporting arrays anemoi-inference reads, and
its dataset.variables_metadata must be empty: a freshly trained checkpoint fails with
KeyError: 'latitudes' otherwise. If it is not empty it is cleared in place (metadata only).
Output goes through extract_lam, the only writer that keeps the diagnostic capacityfactor.
"""

import contextlib
import io
import os
import re
import subprocess
import sys
import tempfile
import threading
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import xarray as xr
from anemoi.utils.checkpoints import load_metadata, replace_metadata

LEAD_TIME = 37                    # hours: forecast steps +3h .. +36h
INITS = {
    "validation": pd.date_range("2024-02-01 00:00", "2024-07-30 08:00", periods=48).round("3h"),
    "test": pd.date_range("2024-08-01 00:00", "2025-07-31 09:00", freq="3h"),
}
N_GPUS = 2
WORKERS_PER_GPU = 3
N_CORES = 24
THREADS = max(1, N_CORES // (N_GPUS * WORKERS_PER_GPU))

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
import paths  # noqa: E402


def finetune_checkpoints(run):
    base = ROOT / "training" / run / "finetune" / "checkpoint"
    hits = sorted(base.glob("*/inference-anemoi-by_epoch-epoch_*.ckpt"))
    ids = {p.parent.name for p in hits}
    if len(ids) != 1:
        raise SystemExit(f"expected one fine-tune run under {base}, found {sorted(ids) or 'none'}")
    return {int(re.search(r"epoch_(\d+)", p.name).group(1)): p for p in hits}


def output_dir(ckpt, period):
    try:
        parts = ckpt.resolve().relative_to(ROOT / "training").parts
        run = parts[0] if parts[1] == "finetune" else f"{parts[0]}_{parts[1]}"
    except ValueError:
        run = "external"
    m = re.search(r"epoch_(\d+)", ckpt.name)
    return HERE / run / period / (f"e{int(m.group(1)):03d}" if m else ckpt.stem)


def prepare(ckpt):
    with zipfile.ZipFile(ckpt) as z:
        if not any(n.endswith("anemoi-metadata/latitudes.numpy") for n in z.namelist()):
            raise SystemExit(f"{ckpt.name}: no supporting arrays -- not an inference checkpoint, "
                             f"or its run died before saving them")
    meta, arrays = load_metadata(ckpt, supporting_arrays=True)
    if meta.get("dataset", {}).get("variables_metadata"):
        meta["dataset"]["variables_metadata"] = {}
        with contextlib.redirect_stderr(io.StringIO()):
            replace_metadata(ckpt, meta, arrays)
        print(f"{ckpt.name}: not patched -- cleared dataset.variables_metadata")
    else:
        print(f"{ckpt.name}: already patched")
    return "capacityfactor" in (meta["config"]["data"]["diagnostic"] or [])


def one_forecast(ckpt, init, out, gpu, tmp, k):
    cfg = Path(tmp) / f"{out.stem}.yaml"
    cfg.write_text(f"""checkpoint: {ckpt}
lead_time: {LEAD_TIME}
date: "{init:%Y-%m-%dT%H:%M:%S}"
device: cuda
input:
  dataset:
    dataset:
      cutout:
        - dataset: {k['cerra_power']}
        - dataset: {k['era5_power']}
      min_distance_km: 0
      adjust: all
output:
  extract_lam:
    output:
      netcdf: {out}
""")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS=str(THREADS),
               MKL_NUM_THREADS=str(THREADS),
               PYTHONPATH=os.pathsep.join(filter(None, [str(ROOT / "training"), os.environ.get("PYTHONPATH")])))
    p = subprocess.run(["anemoi-inference", "run", str(cfg)], env=env, capture_output=True, text=True)
    return p.returncode == 0 and out.exists(), p.stderr


def run(ckpt, period):
    ckpt = Path(ckpt)
    has_cf = prepare(ckpt)
    out_dir = output_dir(ckpt, period)
    out_dir.mkdir(parents=True, exist_ok=True)
    todo = [(t, out_dir / f"forecast_{t:%Y%m%d%H%M%S}.nc") for t in INITS[period]]
    todo = [(t, o) for t, o in todo if not o.exists()]
    print(f"{out_dir.relative_to(ROOT)}: {len(INITS[period]) - len(todo)} of {len(INITS[period])} present")
    if not todo:
        return out_dir

    k = paths.locations()
    with tempfile.TemporaryDirectory(prefix="hyghwind_inf_") as tmp:
        t, out = todo[0]
        ok, err = one_forecast(ckpt, t, out, 0, tmp, k)
        if not ok:
            raise SystemExit(f"probe forecast {t} failed. Full stderr -- anemoi's last traceback "
                             f"is often a second error; the cause is above it:\n{err}")
        with xr.open_dataset(out) as f:
            names = set(f.data_vars)
            print(f"probe {t:%Y-%m-%d %H}h: {len(names)} variables, dims {dict(f.sizes)}")
        if "ws100" not in names or (has_cf and "capacityfactor" not in names):
            out.unlink()
            raise SystemExit(f"probe forecast lacks ws100 or capacityfactor: {sorted(names)}")

        rest, lock, done = todo[1:], threading.Lock(), [0]

        def job(item):
            i, (t, out) = item
            ok, err = one_forecast(ckpt, t, out, i % N_GPUS, tmp, k)
            with lock:
                done[0] += 1
                if not ok:
                    print(f"  [{done[0]}/{len(rest)}] FAILED {t}\n{err[-800:]}", flush=True)
                elif done[0] % 25 == 0 or done[0] == len(rest):
                    print(f"  [{done[0]}/{len(rest)}] {t:%Y-%m-%d %H}h", flush=True)
            return ok

        with ThreadPoolExecutor(max_workers=N_GPUS * WORKERS_PER_GPU) as pool:
            failed = sum(not ok for ok in pool.map(job, enumerate(rest)))
    if failed:
        print(f"  {failed} failed -- re-run to retry, existing files are skipped")
    return out_dir


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[2] not in INITS:
        raise SystemExit(f"usage: python inference/forecast.py <checkpoint> {{{','.join(INITS)}}}")
    run(sys.argv[1], sys.argv[2])
