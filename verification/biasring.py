#!/usr/bin/env python3
"""Is the power run's bias local to the farms, or domain-wide? Bias by distance from the BE farms.

    python verification/biasring.py                          # Wx25CF300NoForcing against RegularWeather
    python verification/biasring.py <run> <reference>        # run names or forecast folders

Every inner cell is put in one group by its distance from the nearest Belgian farm cell:

    BE farm cells | <= 10 km | 10-20 km | 20-50 km | 50-100 km | 100-200 km | > 200 km

UK farm cells are left out: they carry a power target too, and would put trained cells into the
rings. For each group, variable and lead: bias (forecast - CERRA), RMSE and centred RMSE
sqrt(RMSE^2 - bias^2), for both runs on the inits they share, and the run's bias minus the
reference's. A step at the farm cells with flat rings means the change is local to where power
is trained; a smooth decay with distance means it leaks through the processor; flat everywhere
means it is not about the farms.

Second, at the BE farm cells only, the change in the 1000 hPa wind is split per wind-direction
sector (8 x 45 deg, by the CERRA direction the wind blows FROM) into an along-flow part (negative
= slower) and a cross-flow part (positive = turned counter-clockwise, negative = clockwise),
relative to the sector's mean CERRA flow. A wake slows the flow along its own direction in every
sector: along-flow negative, cross-flow ~0. A decoder artefact need not respect the flow.

Third, upstream vs downstream: every cell within SIDE_BANDS[-1] km of a BE farm cell (farm cells
themselves excluded) is classed, per case, by where it lies relative to its nearest BE farm cell
and the CERRA 1000 hPa wind at the farms (mean over the farm cells): downstream within 45 deg of
the direction the wind blows TO, upstream within 45 deg of the opposite, lateral otherwise. A wake
lowers the wind downstream and hardly upstream; a general local adjustment would not care. Only
cases whose farm-mean CERRA ws100 lies in SIDE_WS are used.

Fourth, maps: for every cell within MAP_KM of a BE farm cell, the mean MAP_VAR change per wind
sector of the farm-mean CERRA wind (a wake is a plume pointing where the wind blows), and a
flow-aligned composite: each case rotated so that the wind blows along +x, offsets from the BE
farm centroid binned at MAP_BIN_KM. The same SIDE_WS filter applies. A difference fixed in place
(the UK farms, the coast, a domain-wide pattern) does not turn with the wind, but in the composite
it is smeared into rings around the centroid. So the sector maps and the composite are also shown
as anomalies: each cell's all-direction mean change ("all" map) subtracted first. What is left
turns with the wind: a wake is then a dipole, negative downstream and positive upstream.

With UK_KM set, cells within UK_KM of a UK farm cell are left out of the upstream/downstream split and the maps:
the UK farms carry a power target too, and their own adjustment would pass for a BE wake.

Prints every number; saves verification/biasring_<run>_<ref>.png, ..._sectors.png, ..._sides.png
and ..._maps.png.
"""

import sys
from multiprocessing import Pool
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from anemoi.datasets import open_dataset
from scipy.spatial import cKDTree

from scorecard import test_files, to_180

VARS = ["ws100", "ws10", "u_1000", "v_1000", "msl", "t2m"]   # any CERRA variables, e.g. "t_850", "q_1000", "z_500"
RINGS = [10.0, 20.0, 50.0, 100.0, 200.0]   # km from the nearest BE farm cell
LEADS = list(range(3, 37, 3))
SHOW_LEADS = [3, 12, 24, 36]
N_WORKERS = 8
SECTORS = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
SAVE_DATA = False                    # also write the tables as CSV to verification/data/
SIDE_BANDS = [0.0, 10.0, 20.0, 50.0, 100.0]   # km from the nearest BE farm cell, upstream/downstream split
SIDE_VARS = ["ws100", "ws10"]
SIDE_WS = (0.0, np.inf)              # m/s: only cases with the farm-mean CERRA ws100 in this range, e.g. (4, 12)
SIDES = ["downstream", "lateral", "upstream"]
SIDE_COS = np.cos(np.radians(45.0))
MAP_KM = 150.0                       # cells within this distance of a BE farm cell go on the maps
MAP_BIN_KM = 5.0                     # grid spacing of the flow-aligned composite
MAP_VAR = "ws100"
UK_KM = None                         # km; cells this close to a UK farm cell leave the sides and maps (None = keep all)
COMP_MIN_N = 0.2                     # composite bins with fewer cases than this fraction of the maximum are blanked

SECTOR_VARS = ["u_1000", "v_1000", "ws100"]  # always read: the wind-direction split needs them
ALL = list(dict.fromkeys(VARS + SECTOR_VARS + SIDE_VARS + [MAP_VAR]))

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
import paths  # noqa: E402


def score_block(args):
    files, truth_path, t2f, onehot, (near, band, ox, oy, nb), (mp, mx, my, nbin) = args
    truth = open_dataset(truth_path)
    d2i = {pd.Timestamp(d): i for i, d in enumerate(truth.dates)}
    vidx = [truth.name_to_index[v] for v in ALL]
    V, L, G = len(ALL), len(LEADS), onehot.shape[1]
    sse, se, n = (np.zeros((V, L, G)) for _ in range(3))
    sec = np.zeros((len(SECTORS), 6))         # truth u, truth v, err u, err v, err ws100, count
    be = np.nonzero(onehot[:, 0])[0]
    iu, iv, iw = ALL.index("u_1000"), ALL.index("v_1000"), ALL.index("ws100")
    isv = [ALL.index(v) for v in SIDE_VARS]
    side_s, side_n = np.zeros((len(SIDE_VARS), nb * 3)), np.zeros((len(SIDE_VARS), nb * 3))
    im = ALL.index(MAP_VAR)
    map_s, map_n = np.zeros((len(SECTORS), mp.size)), np.zeros((len(SECTORS), mp.size))
    comp_s, comp_n = np.zeros((nbin, nbin)), np.zeros((nbin, nbin))
    dirs = []
    cache = {}
    for init, path in files:
        cache = {t: a for t, a in cache.items() if t > init}
        with xr.open_dataset(path) as f:
            pos = {pd.Timestamp(t): j for j, t in enumerate(f.time.values)}
            fc = np.stack([f[v].values[:, t2f] for v in ALL], 1)
        for k, h in enumerate(LEADS):
            vt = init + pd.Timedelta(hours=h)
            if vt not in pos or vt not in d2i:
                continue
            if vt not in cache:
                cache[vt] = truth[d2i[vt]][vidx, 0, :]
            d = fc[pos[vt]].astype(np.float64) - cache[vt]
            ok = np.isfinite(d)
            dz = np.where(ok, d, 0.0)
            sse[:, k] += (dz * dz) @ onehot
            se[:, k] += dz @ onehot
            n[:, k] += ok.astype(np.float64) @ onehot
            tu, tv = cache[vt][iu, be], cache[vt][iv, be]
            frm = (np.degrees(np.arctan2(-tu, -tv)) + 360.0) % 360.0
            s = ((frm + 22.5) // 45).astype(int) % len(SECTORS)
            good = ok[iu, be] & ok[iv, be] & ok[iw, be]
            for col, val in enumerate((tu, tv, d[iu, be], d[iv, be], d[iw, be])):
                np.add.at(sec[:, col], s[good], val[good])
            np.add.at(sec[:, 5], s[good], 1.0)
            if not SIDE_WS[0] <= np.nanmean(cache[vt][iw, be]) < SIDE_WS[1]:
                continue
            mu, mv = np.nanmean(tu), np.nanmean(tv)              # farm-mean CERRA wind, blowing TO (mu, mv)
            sp = np.hypot(mu, mv)
            if not sp > 0:
                continue
            c = (ox * mu + oy * mv) / sp                          # cos(angle) between the cell's offset and the flow
            key = band * 3 + np.where(c > SIDE_COS, 0, np.where(c < -SIDE_COS, 2, 1))
            for j, vi in enumerate(isv):
                x = d[vi, near]
                okx = np.isfinite(x)
                np.add.at(side_s[j], key[okx], x[okx])
                np.add.at(side_n[j], key[okx], 1.0)
            x = d[im, mp]
            okm = np.isfinite(x)
            sc = int(((np.degrees(np.arctan2(-mu, -mv)) + 360.0) % 360.0 + 22.5) // 45) % len(SECTORS)
            map_s[sc, okm] += x[okm]
            map_n[sc, okm] += 1.0
            ex, ey = mu / sp, mv / sp
            dirs.append((ex, ey))
            b, inb = comp_bin(mx, my, ex, ey, nbin)
            inb &= okm
            comp_s += np.bincount(b[inb], x[inb], nbin * nbin).reshape(nbin, nbin)
            comp_n += np.bincount(b[inb], minlength=nbin * nbin).reshape(nbin, nbin)
    return sse, se, n, sec, side_s, side_n, map_s, map_n, comp_s, comp_n, np.array(dirs).reshape(-1, 2)


def comp_bin(mx, my, ex, ey, nbin):
    """Flat composite bin (cross x along) of every map cell for a flow along (ex, ey), and whether it is inside."""
    ix = np.floor((mx * ex + my * ey + MAP_KM) / MAP_BIN_KM).astype(int)     # along the flow
    iy = np.floor((-mx * ey + my * ex + MAP_KM) / MAP_BIN_KM).astype(int)    # across, + = left
    inb = (ix >= 0) & (ix < nbin) & (iy >= 0) & (iy < nbin)
    return np.where(inb, iy * nbin + ix, 0), inb


def main():
    run, ref = (sys.argv[1:3] if len(sys.argv) == 3 else ("Wx25CF300NoForcing", "RegularWeather"))
    k = paths.locations()
    (rl, rd, rf), (ql, qd, qf) = test_files(run), test_files(ref)
    names_common = sorted(set(rf) & set(qf))
    print(f"{rl}: {len(rf)} forecasts | {ql}: {len(qf)} forecasts | {len(names_common)} common inits")

    truth = open_dataset(k["cerra_power"])
    lat, lon = np.asarray(truth.latitudes, float), to_180(truth.longitudes)
    with xr.open_dataset(rf[names_common[0]]) as f:
        flat, flon = np.asarray(f.latitude.values, float), to_180(f.longitude.values)
    dist, t2f = cKDTree(np.c_[flon, flat]).query(np.c_[lon, lat], k=1)
    assert flat.size == lat.size and dist.max() < 1e-4, "forecast grid != CERRA grid"

    tt = pd.read_csv(ROOT / "data" / "power" / "turbines.csv")
    coslat = np.cos(np.radians(lat.mean()))
    _, tc = cKDTree(np.c_[lon * coslat, lat]).query(
        np.c_[to_180(tt.longitude) * coslat, tt.latitude.to_numpy()], k=1)
    be, uk = np.unique(tc[tt.region.values == "BE"]), np.unique(tc[tt.region.values == "UK"])

    ck = np.cos(np.radians(lat[be].mean()))
    dbe, nn = cKDTree(np.c_[lon[be] * ck, lat[be]]).query(np.c_[lon * ck, lat], k=1)
    km = dbe * 111.195
    grp = np.full(lat.size, len(RINGS) + 1)
    for g, edge in reversed(list(enumerate(RINGS))):
        grp[km <= edge] = g + 1
    grp[uk] = -1
    grp[be] = 0
    groups = (["BE farm cells"] + [f"<= {RINGS[0]:.0f} km"]
              + [f"{RINGS[i - 1]:.0f}-{RINGS[i]:.0f} km" for i in range(1, len(RINGS))] + [f"> {RINGS[-1]:.0f} km"])
    G = len(groups)
    onehot = np.zeros((lat.size, G))
    keep = grp >= 0
    onehot[np.nonzero(keep)[0], grp[keep]] = 1.0
    counts = onehot.sum(0).astype(int)
    print("\ncell groups, by distance from the nearest BE farm cell:")
    for g, nm in enumerate(groups):
        print(f"  {nm:15s} {counts[g]:7d} cells")
    print(f"  {'UK farm cells':15s} {(~keep).sum():7d} cells (left out)\n")

    duk, _ = cKDTree(np.c_[lon[uk] * ck, lat[uk]]).query(np.c_[lon * ck, lat], k=1)
    far_uk = duk * 111.195 > UK_KM if UK_KM is not None else np.ones(lat.size, bool)
    print(f"left out of the sides and maps: {(~far_uk & (km <= MAP_KM)).sum()} cells within {UK_KM} km "
          f"of a UK farm cell\n")
    near = np.nonzero((grp > 0) & (km <= SIDE_BANDS[-1]) & far_uk)[0]   # non-farm cells near the BE farms
    ox = (lon[near] - lon[be][nn[near]]) * ck * 111.195       # km east of the nearest BE farm cell
    oy = (lat[near] - lat[be][nn[near]]) * 111.195            # km north
    r = np.hypot(ox, oy)
    ox, oy = ox / r, oy / r
    nb = len(SIDE_BANDS) - 1
    band = np.searchsorted(SIDE_BANDS[1:], km[near], side="left")
    bands = [f"{SIDE_BANDS[i]:.0f}-{SIDE_BANDS[i + 1]:.0f} km" for i in range(nb)]
    side = (near, band, ox, oy, nb)

    mp = np.nonzero((km <= MAP_KM) & far_uk)[0]               # map cells, BE farm cells included
    clon, clat = lon[be].mean(), lat[be].mean()               # BE farm centroid
    mx, my = (lon[mp] - clon) * ck * 111.195, (lat[mp] - clat) * 111.195
    nbin = int(round(2 * MAP_KM / MAP_BIN_KM))
    mapping = (mp, mx, my, nbin)

    stats = {}
    for label, files in ((rl, rf), (ql, qf)):
        items = sorted((pd.to_datetime(nm[9:23], format="%Y%m%d%H%M%S"), files[nm]) for nm in names_common)
        blocks = [b for b in np.array_split(np.arange(len(items)), N_WORKERS * 4) if b.size]
        with Pool(N_WORKERS) as pool:
            parts = pool.map(score_block, [([items[i] for i in b], k["cerra_power"], t2f, onehot, side, mapping)
                                           for b in blocks])
        sse, se, n, sec, ss, sn, ms, mn, cs, cn = (sum(p[i] for p in parts) for i in range(10))
        dirs = np.concatenate([p[10] for p in parts])
        rmse, bias = np.sqrt(sse / n), se / n
        stats[label] = {"bias": bias, "rmse": rmse, "crmse": np.sqrt(np.maximum(rmse ** 2 - bias ** 2, 0)),
                        "sec": sec, "side": ss / np.where(sn > 0, sn, np.nan), "side_n": sn,
                        "map_s": ms, "map_n": mn, "comp_s": cs, "comp_n": cn, "dirs": dirs}

    ki = [LEADS.index(h) for h in SHOW_LEADS]
    for name in VARS:
        v = ALL.index(name)
        print("=" * 96)
        print(f"{name}   bias = forecast - CERRA   (rmse / centred rmse in brackets at +{SHOW_LEADS[-1]} h)")
        print(f"{'group':15s} {'run':22s}" + "".join(f"{f'+{h}h':>10s}" for h in SHOW_LEADS) + "    rmse   crmse")
        for g, nm in enumerate(groups):
            for label in (ql, rl):
                s = stats[label]
                print(f"{nm if label == ql else '':15s} {label:22s}" + "".join(f"{s['bias'][v, kk, g]:10.4f}" for kk in ki)
                      + f"  {s['rmse'][v, ki[-1], g]:7.4f} {s['crmse'][v, ki[-1], g]:7.4f}")
            dl = stats[rl]["bias"][v, :, g] - stats[ql]["bias"][v, :, g]
            print(f"{'':15s} {'difference':22s}" + "".join(f"{dl[kk]:10.4f}" for kk in ki))
        print()

    sr, sq = stats[rl]["sec"], stats[ql]["sec"]
    cnt = sq[:, 5]
    mu, mv = sq[:, 0] / cnt, sq[:, 1] / cnt
    speed = np.hypot(mu, mv)
    ux, uy = mu / speed, mv / speed
    du = sr[:, 2] / cnt - sq[:, 2] / cnt
    dv = sr[:, 3] / cnt - sq[:, 3] / cnt
    dws = sr[:, 4] / cnt - sq[:, 4] / cnt
    along, cross = du * ux + dv * uy, -du * uy + dv * ux
    print("=" * 96)
    print(f"BE farm cells, by CERRA wind direction (from) at 1000 hPa, all leads pooled: {rl} minus {ql}")
    print(f"{'sector':>6s} {'cases':>8s} {'share':>6s} {'mean flow':>10s} {'d u':>8s} {'d v':>8s} "
          f"{'along':>8s} {'cross':>8s} {'d ws100':>8s}")
    for i, nm in enumerate(SECTORS):
        print(f"{nm:>6s} {int(cnt[i]):8d} {cnt[i] / cnt.sum():6.1%} {speed[i]:8.2f}ms {du[i]:8.3f} {dv[i]:8.3f} "
              f"{along[i]:8.3f} {cross[i]:8.3f} {dws[i]:8.3f}")
    w = cnt / cnt.sum()
    print(f"{'all':>6s} {int(cnt.sum()):8d} {'':6s} {'':10s} {(du * w).sum():8.3f} {(dv * w).sum():8.3f} "
          f"{(along * w).sum():8.3f} {(cross * w).sum():8.3f} {(dws * w).sum():8.3f}")
    print("  along < 0: slower along the flow; cross > 0: turned counter-clockwise (backed), < 0: clockwise (veered)\n")

    sd = (stats[rl]["side"] - stats[ql]["side"]).reshape(len(SIDE_VARS), nb, 3)
    sn = stats[ql]["side_n"].reshape(len(SIDE_VARS), nb, 3)
    print("=" * 96)
    print(f"Upstream vs downstream of the BE farms, by CERRA 1000 hPa wind at the farms, all leads pooled, "
          f"farm-mean ws100 in [{SIDE_WS[0]:g}, {SIDE_WS[1]:g}) m/s: {rl} minus {ql}")
    for j, name in enumerate(SIDE_VARS):
        print(f"{name:10s} {'band':>10s}" + "".join(f"{sdn:>12s}" for sdn in SIDES) + "   down - up   (cell-cases down/lat/up)")
        for b in range(nb):
            print(f"{'':10s} {bands[b]:>10s}" + "".join(f"{sd[j, b, i]:12.4f}" for i in range(3))
                  + f"   {sd[j, b, 0] - sd[j, b, 2]:9.4f}   ({int(sn[j, b, 0])}/{int(sn[j, b, 1])}/{int(sn[j, b, 2])})")
    print("  a wake: downstream clearly more negative than upstream, the gap shrinking with distance\n")

    def mean(sum_, n_):
        return sum_ / np.where(n_ > 0, n_, np.nan)
    R, Q = stats[rl], stats[ql]
    dmap = mean(R["map_s"], R["map_n"]) - mean(Q["map_s"], Q["map_n"])                          # sector x cell
    dall = mean(R["map_s"].sum(0), R["map_n"].sum(0)) - mean(Q["map_s"].sum(0), Q["map_n"].sum(0))
    dcomp = mean(R["comp_s"], R["comp_n"]) - mean(Q["comp_s"], Q["comp_n"])                      # cross x along
    amap = dmap - dall                                        # what turns with the wind
    fix_s, fix_n, ok_all = np.zeros(nbin * nbin), np.zeros(nbin * nbin), np.isfinite(dall)
    for ex, ey in Q["dirs"]:                                  # the fixed part, binned exactly as the cases were
        b, inb = comp_bin(mx, my, ex, ey, nbin)
        inb &= ok_all
        fix_s += np.bincount(b[inb], dall[inb], nbin * nbin)
        fix_n += np.bincount(b[inb], minlength=nbin * nbin)
    acomp = dcomp - mean(fix_s, fix_n).reshape(nbin, nbin)
    sparse = Q["comp_n"] < COMP_MIN_N * Q["comp_n"].max()
    centres = -MAP_KM + MAP_BIN_KM * (np.arange(nbin) + 0.5)
    ax_, cr_ = np.meshgrid(centres, centres)
    core = np.abs(cr_) <= 10
    print("=" * 96)
    print(f"Flow-aligned composite of {MAP_VAR}, {rl} minus {ql} (wind blowing along +x, |cross| <= 10 km, "
          f"{len(Q['dirs'])} cases):")
    print(f"  {'along':>18s} {'change':>8s} {'anomaly':>8s}")
    for lo, hi in ((-100, -50), (-50, -10), (-10, 10), (10, 50), (50, 100)):
        m = core & (ax_ >= lo) & (ax_ < hi)
        print(f"  {lo:+5d} .. {hi:+5d} km: {np.nanmean(dcomp[m]):8.4f} {np.nanmean(acomp[m]):8.4f}")
    print("  a wake: change negative downstream (+x), ~0 upstream; anomaly negative downstream, positive upstream\n")

    if SAVE_DATA:
        d = HERE / "data"
        d.mkdir(exist_ok=True)
        tag = f"{rl}_{ql}".replace("/", "-")
        rows = [{"run": label, "group": nm, "variable": name, "lead_h": h,
                 **{q: stats[label][q][v, kk, g] for q in ("bias", "rmse", "crmse")}}
                for label in (rl, ql) for g, nm in enumerate(groups) for name in VARS
                for v in [ALL.index(name)] for kk, h in enumerate(LEADS)]
        pd.DataFrame(rows).to_csv(d / f"biasring_{tag}.csv", index=False, float_format="%.6g")
        pd.DataFrame({"sector": SECTORS, "cases": cnt.astype(int), "share": cnt / cnt.sum(), "mean_flow_ms": speed,
                      "d_u": du, "d_v": dv, "along": along, "cross": cross, "d_ws100": dws}).to_csv(
            d / f"biasring_{tag}_sectors.csv", index=False, float_format="%.6g")
        pd.DataFrame([{"variable": name, "band": bands[b], "side": SIDES[i], "d_bias": sd[j, b, i],
                       "cell_cases": int(sn[j, b, i])}
                      for j, name in enumerate(SIDE_VARS) for b in range(nb) for i in range(3)]).to_csv(
            d / f"biasring_{tag}_sides.csv", index=False, float_format="%.6g")
        kind = np.where(np.isin(mp, be), "BE farm", np.where(np.isin(mp, uk), "UK farm", ""))
        rows = [pd.DataFrame({"lat": lat[mp], "lon": lon[mp], "farm": kind, "sector": nm, "d_bias": vals,
                              "d_anom": anom, "n": cnt_})
                for nm, vals, anom, cnt_ in [(SECTORS[i], dmap[i], amap[i], Q["map_n"][i]) for i in range(len(SECTORS))]
                + [("all", dall, np.zeros_like(dall), Q["map_n"].sum(0))]]
        pd.concat(rows).to_csv(d / f"biasring_{tag}_map.csv", index=False, float_format="%.6g")
        pd.DataFrame({"along_km": ax_.ravel(), "cross_km": cr_.ravel(), "d_bias": dcomp.ravel(),
                      "d_anom": acomp.ravel(), "n": Q["comp_n"].ravel()}).to_csv(d / f"biasring_{tag}_composite.csv", index=False,
                                                        float_format="%.6g")
        print(f"saved data: {d.relative_to(ROOT)}/biasring_{tag}{{,_sectors,_sides,_map,_composite}}.csv")

    fig2, ax2 = plt.subplots(figsize=(8, 4.2), layout="constrained")
    x = np.arange(len(SECTORS))
    ax2.bar(x - 0.27, along, 0.27, label="along-flow (1000 hPa)")
    ax2.bar(x, cross, 0.27, label="cross-flow (1000 hPa)")
    ax2.bar(x + 0.27, dws, 0.27, label="ws100 bias")
    ax2.axhline(0, color="0.5", lw=1)
    ax2.set_xticks(x, [f"{s}\n{c / cnt.sum():.0%}" for s, c in zip(SECTORS, cnt)])
    ax2.set(xlabel="wind from (share of cases)", ylabel=f"{rl} - {ql} [m/s]",
            title="BE farm cells: wind change by direction -- a wake is along-flow < 0, cross ~ 0")
    ax2.grid(alpha=0.3, axis="y")
    ax2.legend(fontsize=8)
    out2 = HERE / f"biasring_{rl}_{ql}_sectors.png".replace("/", "-")
    fig2.savefig(out2, dpi=150)
    print(f"saved {out2.relative_to(ROOT)}")

    fig3, axs3 = plt.subplots(1, len(SIDE_VARS), figsize=(5 * len(SIDE_VARS), 3.75), layout="constrained", squeeze=False)
    for j, (ax, name) in enumerate(zip(axs3[0], SIDE_VARS)):
        for i, (sdn, mk) in enumerate(zip(SIDES, ("v", "o", "^"))):
            ax.plot(range(nb), sd[j, :, i], marker=mk, label=sdn)
        ax.axhline(0, color="0.5", lw=1)
        ax.set_xticks(range(nb), bands, fontsize=8)
        ax.set(title=name, xlabel="distance from the nearest BE farm cell", ylabel=f"bias {rl} - bias {ql}")
        ax.grid(alpha=0.3)
    axs3[0, 0].legend(fontsize=8)
    fig3.suptitle(f"Upstream vs downstream of the BE farms (CERRA wind at the farms), ws100 in "
                  f"[{SIDE_WS[0]:g}, {SIDE_WS[1]:g}) m/s")
    out3 = HERE / f"biasring_{rl}_{ql}_sides.png".replace("/", "-")
    fig3.savefig(out3, dpi=150)
    print(f"saved {out3.relative_to(ROOT)}")

    lim = np.nanpercentile(np.abs(amap), 98)
    layout = [["NW", "N", "NE"], ["W", "all", "E"], ["SW", "S", "SE"]]
    fig4, axs4 = plt.subplots(3, 4, figsize=(17, 12), layout="constrained",
                              gridspec_kw={"width_ratios": [1, 1, 1, 1.25]})
    for r_, row in enumerate(layout):
        for c_, nm in enumerate(row):
            ax = axs4[r_, c_]
            vals = dall if nm == "all" else amap[SECTORS.index(nm)]
            sc_ = ax.scatter(lon[mp], lat[mp], c=vals, s=6, cmap="RdBu_r", vmin=-lim, vmax=lim, marker="s")
            ax.scatter(lon[be], lat[be], s=6, facecolors="none", edgecolors="k", lw=0.6, marker="s")
            ax.set_title("all directions (subtracted)" if nm == "all" else f"wind from {nm}, anomaly", fontsize=10)
            ax.set_aspect(1 / ck)
    fig4.colorbar(sc_, ax=axs4[:, :3], shrink=0.6, label=f"{MAP_VAR} bias {rl} - {ql}")
    gs = axs4[0, 3].get_gridspec()
    for a in axs4[:, 3]:
        a.remove()
    axc = fig4.add_subplot(gs[:, 3])
    show = np.where(sparse, np.nan, acomp)
    cl = np.nanpercentile(np.abs(show), 98)
    imc = axc.pcolormesh(centres, centres, show, cmap="RdBu_r", vmin=-cl, vmax=cl, shading="nearest")
    axc.set_aspect(1)
    axc.axhline(0, color="0.5", lw=0.5)
    axc.axvline(0, color="0.5", lw=0.5)
    axc.set(xlabel="km along the flow (wind blows to +x)", ylabel="km across the flow (+ = left)",
            title="flow-aligned anomaly composite, farm centroid at 0")
    fig4.colorbar(imc, ax=axc, shrink=0.5, label=f"{MAP_VAR} bias {rl} - {ql}")
    out4 = HERE / f"biasring_{rl}_{ql}_maps.png".replace("/", "-")
    fig4.savefig(out4, dpi=130)
    print(f"saved {out4.relative_to(ROOT)}")

    ncol = min(3, len(VARS))
    nrow = -(-len(VARS) // ncol)
    fig, axs = plt.subplots(nrow, ncol, figsize=(5 * ncol, 3.75 * nrow), layout="constrained", squeeze=False)
    for ax in axs.ravel()[len(VARS):]:
        ax.axis("off")
    for ax, name in zip(axs.ravel(), VARS):
        v = ALL.index(name)
        for kk, h in zip(ki, SHOW_LEADS):
            ax.plot(range(G), stats[rl]["bias"][v, kk] - stats[ql]["bias"][v, kk], "o-", ms=4, label=f"+{h} h")
        ax.axhline(0, color="0.5", lw=1)
        ax.set_xticks(range(G), groups, rotation=25, ha="right", fontsize=7)
        ax.set(title=name, ylabel=f"bias {rl} - bias {ql}")
        ax.grid(alpha=0.3)
    axs[0, 0].legend(fontsize=7)
    fig.suptitle(f"{rl} minus {ql}: bias by distance from the BE farm cells, {len(names_common)} inits")
    out = HERE / f"biasring_{rl}_{ql}.png".replace("/", "-")
    fig.savefig(out, dpi=150)
    print(f"saved {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
