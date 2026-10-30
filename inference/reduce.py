#!/usr/bin/env python3
"""The test year from one checkpoint, kept small: forecast, reduce, delete.

    python inference/reduce.py <inference checkpoint>

Writes inference/reduced/<run>/<tag>/forecast_<init>.nc, one per test init (<run> and <tag> as
forecast.py names them), holding what power.py and scorecard.py need and nothing else:

  - the forecast at the BE farm cells: SLIM_VARS at every time step (lead 0 included), same layout
    as a full forecast, so power.py and powertransformer/apply.py read the folder as a full one;
  - sse, n: per scorecard variable, lead and cell group (BE farm cells, UK farm cells, the rest),
    the sum of squared error against CERRA and the count of finite cells. scorecard.py takes the
    RMSE of the domain (all three groups) and of its REGION from these.

Kept per init, so runs are still paired on their common inits afterwards. A full forecast is
deleted as soon as its reduced file is written; at most N_GPUS x WORKERS_PER_GPU exist at once, in
inference/reduced/<run>/<tag>_full/. A full forecast already in inference/<run>/test/<tag>/ is
reduced and left in place.

Inits whose reduced file exists are skipped, so a re-run only does what is missing. Refuses to start
forecasting while anemoi-training runs on this machine: the two would share the GPUs.
"""

import subprocess
import sys
import tempfile
import threading
import traceback
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from anemoi.datasets import open_dataset
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "verification"))
import forecast  # noqa: E402
import paths  # noqa: E402
from scorecard import LEADS, VARS, to_180  # noqa: E402

SLIM_VARS = ["ws100",                                                      # power curve
             "ws10", "wdir100_cos", "wdir100_sin", "wdir10_cos", "wdir10_sin",   # + ws100: power transformer
             "capacityfactor"]                                             # direct; power runs only
GROUPS = ["BE farm cells", "UK farm cells", "other"]
TRUTH_CACHE = 48                  # valid times kept in memory; the workers run consecutive inits


def cell_groups(lat, lon):
    """Group of every CERRA cell, the farm cells found as scorecard.py finds them; the BE farm cells."""
    farms = pd.read_csv(ROOT / "data" / "power" / "farms.csv")
    tt = pd.read_csv(ROOT / "data" / "power" / "turbines.csv")
    coslat = np.cos(np.radians(lat.mean()))
    _, tc = cKDTree(np.c_[lon * coslat, lat]).query(
        np.c_[to_180(tt.longitude) * coslat, tt.latitude.to_numpy()], k=1)
    be, uk = (np.unique(tc[tt.farm.isin(farms[farms.region == r].farm).values]) for r in ("BE", "UK"))
    assert not np.intersect1d(be, uk).size, "a cell holds both BE and UK turbines"
    grp = np.full(lat.size, GROUPS.index("other"))
    grp[uk] = GROUPS.index("UK farm cells")
    grp[be] = GROUPS.index("BE farm cells")
    onehot = np.zeros((lat.size, len(GROUPS)))
    onehot[np.arange(lat.size), grp] = 1.0
    return onehot, be


def main():
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    ckpt = Path(sys.argv[1]).resolve()
    has_cf = forecast.prepare(ckpt)
    full_dir = forecast.output_dir(ckpt, "test")
    run, tag = full_dir.parent.parent.name, full_dir.name
    out_dir = HERE / "reduced" / run / tag
    work = HERE / "reduced" / run / f"{tag}_full"
    out_dir.mkdir(parents=True, exist_ok=True)
    work.mkdir(exist_ok=True)

    def name(t):
        return f"forecast_{t:%Y%m%d%H%M%S}.nc"

    inits = forecast.INITS["test"]
    todo = [t for t in inits if not (out_dir / name(t)).exists()]
    print(f"{out_dir.relative_to(ROOT)}: {len(inits) - len(todo)} of {len(inits)} reduced")
    if not todo:
        return
    if (any(not (full_dir / name(t)).exists() and not (work / name(t)).exists() for t in todo)
            and subprocess.run(["pgrep", "-f", "anemoi-training"], capture_output=True).returncode == 0):
        raise SystemExit("anemoi-training is running here: forecasts would share its GPUs. Start this after training.")

    k = paths.locations()
    truth = open_dataset(k["cerra_power"])
    tlat, tlon = np.asarray(truth.latitudes, float), to_180(truth.longitudes)
    d2i = {pd.Timestamp(d): i for i, d in enumerate(truth.dates)}
    vidx = [truth.name_to_index[v] for v in VARS]
    onehot, be = cell_groups(tlat, tlon)
    print(f"cell groups: " + ", ".join(f"{g} {int(c)}" for g, c in zip(GROUPS, onehot.sum(0))))

    cache, lock = OrderedDict(), threading.Lock()

    def truth_at(vt):
        with lock:
            if vt not in cache:
                cache[vt] = truth[d2i[vt]][vidx, 0, :]
                if len(cache) > TRUTH_CACHE:
                    cache.popitem(last=False)
            return cache[vt]

    def source(t, gpu, tmp):
        """(full forecast of init t, whether it is ours to delete); runs the forecast if needed."""
        if (full_dir / name(t)).exists():
            return full_dir / name(t), False
        src = work / name(t)
        if not src.exists():
            ok, err = forecast.one_forecast(ckpt, t, src, gpu, tmp, k)
            if not ok:
                src.unlink(missing_ok=True)
                raise RuntimeError(f"forecast failed:\n{err[-800:]}")
        return src, True

    def reduce(src, init, t2f):
        with xr.open_dataset(src) as f:
            pos = {pd.Timestamp(t): j for j, t in enumerate(f.time.values)}
            cell = f["ws100"].dims[-1]
            fc = np.stack([f[v].values[:, t2f] for v in VARS], 1)                  # (T, V, C), truth order
            keep = [v for v in SLIM_VARS if v in f] + [c for c in ("latitude", "longitude") if c in f.data_vars]
            slim = f[keep].isel({cell: t2f[be]}).load()
        sse, n = np.zeros((len(VARS), len(LEADS), len(GROUPS))), np.zeros((len(VARS), len(LEADS), len(GROUPS)))
        for j, h in enumerate(LEADS):
            vt = init + pd.Timedelta(hours=h)
            if vt not in pos or vt not in d2i:
                continue
            d = fc[pos[vt]].astype(np.float64) - truth_at(vt)
            ok = np.isfinite(d)
            dz = np.where(ok, d, 0.0)
            sse[:, j], n[:, j] = (dz * dz) @ onehot, ok.astype(np.float64) @ onehot
        dims = ("score_variable", "score_lead", "score_group")
        out = slim.assign(sse=(dims, sse), n=(dims, np.rint(n).astype(np.int32)))
        out = out.assign_coords(score_variable=VARS, score_lead=LEADS, score_group=GROUPS)
        out.attrs.update(reduced_from=str(src), checkpoint=str(ckpt))
        for v in out.variables.values():
            v.encoding = {}                   # the full file's chunk sizes do not fit the slim one
        dst = out_dir / name(init)
        tmp = dst.with_suffix(".tmp")
        out.to_netcdf(tmp)
        tmp.rename(dst)

    def one(t, gpu, tmp, t2f):
        src, ours = source(t, gpu, tmp)
        try:
            reduce(src, t, t2f)
        finally:
            if ours:
                src.unlink(missing_ok=True)

    with tempfile.TemporaryDirectory(prefix="hyghwind_red_") as tmp:
        t = todo[0]
        try:
            src, ours = source(t, 0, tmp)
        except RuntimeError as e:
            raise SystemExit(f"probe forecast {t} failed. Anemoi's last traceback is often a second error; "
                             f"the cause is above it:\n{e}")
        with xr.open_dataset(src) as f:
            names = set(f.data_vars)
            flat, flon = np.asarray(f.latitude.values, float), to_180(f.longitude.values)
        need = (set(VARS) | set(SLIM_VARS)) - (set() if has_cf else {"capacityfactor"})
        if need - names:
            raise SystemExit(f"probe forecast {src} lacks {sorted(need - names)}")
        dist, t2f = cKDTree(np.c_[flon, flat]).query(np.c_[tlon, tlat], k=1)
        assert flat.size == tlat.size and dist.max() < 1e-4, "forecast grid != CERRA grid"
        try:
            reduce(src, t, t2f)
        finally:
            if ours:
                src.unlink(missing_ok=True)
        with xr.open_dataset(out_dir / name(t)) as f:
            print(f"probe {t:%Y-%m-%d %H}h: reduced to {sorted(f.data_vars)}, {dict(f.sizes)}")

        rest, done, failed = todo[1:], [0], [0]

        def job(item):
            i, t = item
            try:
                one(t, i % forecast.N_GPUS, tmp, t2f)
                err = None
            except Exception as e:                # one bad init must not stop the year
                err = str(e) if isinstance(e, RuntimeError) else traceback.format_exc()
            with lock:
                done[0] += 1
                if err:
                    failed[0] += 1
                    print(f"  [{done[0]}/{len(rest)}] FAILED {t}\n{err[-800:]}", flush=True)
                elif done[0] % 25 == 0 or done[0] == len(rest):
                    print(f"  [{done[0]}/{len(rest)}] {t:%Y-%m-%d %H}h", flush=True)

        with ThreadPoolExecutor(max_workers=forecast.N_GPUS * forecast.WORKERS_PER_GPU) as pool:
            list(pool.map(job, enumerate(rest)))
    if failed[0]:
        print(f"  {failed[0]} failed -- re-run to retry, reduced inits are skipped")
    if not any(work.iterdir()):
        work.rmdir()


if __name__ == "__main__":
    main()
