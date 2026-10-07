"""Attribute OSM turbine points to named wind farms, writing one coordinate CSV per farm.

OSM holds turbines and farms as unrelated layers: points carry no farm name, plant
polygons carry no turbine list. The join is point-in-polygon, validated by requiring
the recovered count to equal the farm's documented turbine count.

Belgian coordinates are not produced here -- they are a tracked input in
boz_coordinates/ and are cleaned by farm_metadata.py.
"""

import sys
from pathlib import Path

import json
import numpy as np
import pandas as pd
from matplotlib.path import Path as MplPath
from scipy.spatial import cKDTree
from sklearn.cluster import DBSCAN

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import paths  # noqa: E402

CFG = paths.load()
OSM = CFG["repo"] / "power" / "osm"
OUT = CFG["out"]["power"] / "coordinates"

EARTH_KM_PER_DEG = 111.195
BURBO_SPLIT_M = 650.0   # SWT-3.6-107 pack at ~553 m, V164-8.0 at ~1010 m

# poly      name of the OSM plant polygon
# minus     subtract the turbines inside this other polygon
# cluster   (lat, lon) centroid; DBSCAN instead of a polygon
# spacing   "tight" or "wide": split one polygon by nearest-neighbour distance
# n         documented turbine count; doubles as the validation target
# tol       allowed shortfall, 0 unless OSM is known to be incomplete
FARMS = {
    "Barrow":            dict(poly="Barrow Wind Farm", cap=90.0, n=30,
                              fleet={"Vestas-3-V90": 30}),
    "Beatrice":          dict(poly="Beatrice Wind Farm", cap=588.0, n=84,
                              fleet={"Vestas-7-V164": 84}),
    "BurboBank":         dict(poly="Burbo Bank Offshore Wind Farm", spacing="tight",
                              cap=90.0, n=25, fleet={"SiemensSWT-3.6-107": 25}),
    "BurboBankExtension": dict(poly="Burbo Bank Offshore Wind Farm", spacing="wide",
                               cap=254.0, n=32, fleet={"Vestas-8-V164": 32}),
    "Dudgeon":           dict(poly="Dudgeon Offshore Wind Farm", cap=402.0, n=67,
                              fleet={"SiemensSWT-6.0-154": 67}),
    "EastAngliaOne":     dict(poly="East Anglia ONE", cap=714.0, n=102,
                              fleet={"SiemensSWT-7.0-154": 102}),
    "EOWDC":             dict(poly="European Offshore Wind Deployment Centre", cap=96.8, n=11,
                              fleet={"Vestas-8.8-V164": 11}),
    "Galloper":          dict(poly="Galloper Wind Farm", cap=353.0, n=56,
                              fleet={"SiemensSWT-6.0-154": 56}),
    "GreaterGabbard":    dict(poly="Greater Gabbard Wind Farm", cap=504.0, n=140,
                              fleet={"SiemensSWT-3.6-107": 140}),
    # two turbines absent from OSM
    "GwyntyMor":         dict(poly="Gwynt y Môr Offshore Wind Farm", cap=576.0, n=160, tol=2,
                              fleet={"SiemensSWT-3.6-107": 160}),
    # OSM carries one point more than the documented 174
    "HornseaOne":        dict(poly="Hornsea 1 Offshore Wind Farm", cap=1218.0, n=174, tol=1,
                              fleet={"SiemensSWT-7.0-154": 174}),
    # its polygon was redrawn to overlap Hornsea 1; subtracting leaves 164 of 165
    "HornseaTwo":        dict(poly="Hornsea 2 Offshore Wind Farm",
                              minus="Hornsea 1 Offshore Wind Farm", cap=1386.0, n=165, tol=1,
                              fleet={"SiemensGamesaSG-8.4-167DD": 165}),
    "HumberGateway":     dict(poly="Humber Gateway Wind Farm", cap=219.0, n=73,
                              fleet={"Vestas-3.0-V112": 73}),
    "HywindScotland":    dict(poly="Hywind Scotland Wind Farm", cap=30.0, n=5,
                              fleet={"SiemensSWT-6.0-154": 5}),
    "Lincs":             dict(poly="Lincs Wind Farm", cap=270.0, n=75,
                              fleet={"SiemensSWT-3.6-120": 75}),
    "LondonArray":       dict(poly="London Array Wind Farm", cap=630.0, n=175,
                              fleet={"SiemensSWT-3.6-107": 175}),
    "Ormonde":           dict(poly="Ormonde Wind Farm", cap=150.0, n=30,
                              fleet={"Repower-5": 30}),
    "RaceBank":          dict(poly="Race Bank Wind Farm", cap=573.0, n=91,
                              fleet={"SiemensSWT-6.0-154": 91}),
    # no usable polygon
    "Rampion":           dict(cluster=(50.6667, -0.2667), cap=400.0, n=116, tol=4,
                              fleet={"Vestas-3.4-V112": 116}),
    # its polygon was redrawn and now excludes 15 turbines that are present in OSM
    "RobinRigg":         dict(cluster=(54.7500, -3.6333), cap=174.0, n=60, tol=2,
                              fleet={"Vestas-3-V90": 60}),
    "TritonKnoll":       dict(poly="Triton Knoll Wind Farm", cap=857.0, n=90,
                              fleet={"MHIVestas-9.5-V164": 90}),
    "Walney":            dict(poly="Walney 1 & 2", cap=368.0, n=102,
                              fleet={"SiemensSWT-3.6-107": 102},
                              merged_obs=("Walney1", "Walney2")),
    # the Walney 3 polygon is broken, so recover the extension as umbrella minus 1&2
    "WalneyExtension":   dict(poly="Walney Wind Farm", minus="Walney 1 & 2", cap=659.0, n=87,
                              fleet={"SiemensSWT-7.0-154": 40, "MHIVestas-8.25-V164": 47}),
    "WestOfDuddonSands": dict(poly="West of Duddon Sands Wind Farm", cap=389.0, n=108,
                              fleet={"SiemensSWT-3.6-120": 108}),
    "WestermostRough":   dict(poly="Westermost Rough Wind Farm", cap=210.0, n=35,
                              fleet={"SiemensSWT-6.0-154": 35}),
    # the 2 demo turbines inside Gunfleet Sands 3 are a separate metered unit
    "GunfleetSands":     dict(cluster=(51.7167, 1.2139),
                              minus="Gunfleet Sands 3 Offshore Wind Farm",
                              cap=172.8, n=48, tol=4, fleet={"SiemensSWT-3.6-107": 48}),
}

# Excluded, with the reason. Seagreen, Moray East, Sheringham Shoal and Kincardine are
# the four farms Nost (2025) drops because no period of full-capacity operation exists.
EXCLUDED = {
    "Seagreen": "no full-capacity period (Nost 2025)",
    "MorayEast": "no full-capacity period (Nost 2025)",
    "SheringhamShoals": "no full-capacity period (Nost 2025)",
    "Kincardine": "no full-capacity period (Nost 2025)",
    "MorayWest": "commissioned after the observation record",
}


def load_points():
    feats = json.loads((OSM / "UKWindfarms.geojson").read_text())["features"]
    return np.array([f["geometry"]["coordinates"][:2] for f in feats
                     if f["geometry"]["type"] == "Point"])


def load_rings():
    rings = {}
    for f in json.loads((OSM / "UKPolygoncoordinates.geojson").read_text())["features"]:
        name, g = f["properties"].get("name"), f["geometry"]
        if not name:
            continue
        if g["type"] == "Polygon":
            parts = [np.asarray(g["coordinates"][0])]
        elif g["type"] == "MultiPolygon":
            parts = [np.asarray(p[0]) for p in g["coordinates"]]
        else:
            continue
        rings.setdefault(name, []).extend(parts)
    return rings


def inside(pts, rings):
    m = np.zeros(len(pts), bool)
    for r in rings:
        m |= MplPath(r).contains_points(pts)
    return m


def cluster_near(pts, lat, lon, expect):
    near = (np.abs(pts[:, 1] - lat) < 0.35) & (np.abs(pts[:, 0] - lon) < 0.55)
    idx = np.flatnonzero(near)
    if idx.size == 0:
        return np.zeros(len(pts), bool)
    local = np.c_[pts[idx, 0] * EARTH_KM_PER_DEG * np.cos(np.radians(lat)),
                  pts[idx, 1] * EARTH_KM_PER_DEG]
    labels = DBSCAN(eps=2.0, min_samples=3).fit_predict(local)
    best, err = None, None
    for lab in set(labels) - {-1}:
        sel = labels == lab
        e = abs(int(sel.sum()) - expect)
        if err is None or e < err:
            best, err = sel, e
    m = np.zeros(len(pts), bool)
    if best is not None:
        m[idx[best]] = True
    return m


def spacing_mask(pts, mask, which):
    """Split one polygon by nearest-neighbour distance: different rotors pack differently."""
    sel = np.flatnonzero(mask)
    p = pts[sel]
    lat0 = p[:, 1].mean()
    xy = np.c_[p[:, 0] * EARTH_KM_PER_DEG * 1000 * np.cos(np.radians(lat0)),
               p[:, 1] * EARTH_KM_PER_DEG * 1000]
    nn = cKDTree(xy).query(xy, k=2)[0][:, 1]
    keep = nn < BURBO_SPLIT_M if which == "tight" else nn >= BURBO_SPLIT_M
    out = np.zeros(len(pts), bool)
    out[sel[keep]] = True
    return out


def main():
    pts, rings = load_points(), load_rings()
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"turbine points: {len(pts)}")
    print(f"writing to: {OUT}\n")
    print(f"{'farm':20s} {'expect':>6s} {'found':>6s} {'MW':>7s} {'MW/turb':>8s}  status")
    print("-" * 74)

    claimed = np.zeros(len(pts), bool)
    rows, failures = [], []

    for farm, spec in FARMS.items():
        if "cluster" in spec:
            m = cluster_near(pts, *spec["cluster"], spec["n"])
        elif spec["poly"] not in rings:
            failures.append(f"{farm}: polygon {spec['poly']!r} not in the export")
            continue
        else:
            m = inside(pts, rings[spec["poly"]])
        if "minus" in spec:
            m &= ~inside(pts, rings[spec["minus"]])
        if "spacing" in spec:
            m = spacing_mask(pts, m, spec["spacing"])

        overlap = int((m & claimed).sum())
        claimed |= m
        found, tol = int(m.sum()), spec.get("tol", 0)
        ok = abs(found - spec["n"]) <= tol and overlap == 0

        status = "OK" if ok else f"MISMATCH ({found - spec['n']:+d})"
        if overlap:
            status += f" !! {overlap} double-claimed"
        if not ok:
            failures.append(f"{farm}: expected {spec['n']}, found {found}, overlap {overlap}")
        mw_per = spec["cap"] / found if found else float("nan")
        print(f"{farm:20s} {spec['n']:>6d} {found:>6d} {spec['cap']:>7.1f} {mw_per:>8.2f}  {status}")

        fp = pts[m]
        fp = fp[np.lexsort((fp[:, 0], -fp[:, 1]))]
        pd.DataFrame({"NAME": [f"{farm}_{i + 1:03d}" for i in range(len(fp))],
                      "LONGITUDE": fp[:, 0], "LATITUDE": fp[:, 1]}
                     ).to_csv(OUT / f"{farm}_turbines_coords.csv", index=False)
        rows.append(dict(farm=farm, turbines=found, capacity_mw=spec["cap"],
                         mw_per_turbine=mw_per,
                         fleet="; ".join(f"{v}x {k}" for k, v in spec["fleet"].items()),
                         obs_columns=";".join(spec.get("merged_obs", (farm,)))))

    print("-" * 74)
    summary = pd.DataFrame(rows)
    print(f"{'TOTAL':20s} {summary.turbines.sum():>13d} {summary.capacity_mw.sum():>7.1f} MW")
    summary.to_csv(OUT / "uk_farm_summary.csv", index=False)

    print(f"\nexcluded: {len(EXCLUDED)}")
    for name, why in EXCLUDED.items():
        print(f"  {name:20s} {why}")

    if failures:
        print("\nFAILURES")
        for f in failures:
            print(f"  {f}")
        sys.exit(1)
    print("\nall farms reproduce their documented count")


if __name__ == "__main__":
    main()
