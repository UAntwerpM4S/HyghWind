"""Sanity-check a fresh Overpass export before committing it.

Confirms the bbox actually reaches Scotland -- the previous export was silently
clipped at 56.5 N, which removed six farms.
"""

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TURBINES = HERE / "UKWindfarms.geojson"
POLYGONS = HERE / "UKPolygoncoordinates.geojson"
SCOTTISH = ["Beatrice", "European Offshore Wind Deployment Centre", "Hywind",
            "Kincardine", "Moray", "Seagreen"]   # Aberdeen is mapped as the EOWDC


def centroid(geom):
    c = geom["coordinates"]
    while isinstance(c[0], list):
        c = c[0] if isinstance(c[0][0], list) else c
        if not isinstance(c[0][0], list):
            break
    return np.asarray(c).mean(0) if isinstance(c[0], list) else np.asarray(c)


def main():
    for p in (TURBINES, POLYGONS):
        if not p.exists():
            sys.exit(f"missing: {p}")

    d = json.loads(TURBINES.read_text())
    pts = np.array([f["geometry"]["coordinates"][:2] for f in d["features"]])
    print(f"turbines : {len(pts)} points   lat {pts[:,1].min():.2f}..{pts[:,1].max():.2f}"
          f"   lon {pts[:,0].min():.2f}..{pts[:,0].max():.2f}")
    print(f"           {(pts[:,1] > 56.5).sum()} north of 56.5N   exported {d.get('timestamp','?')}")

    d = json.loads(POLYGONS.read_text())
    named = {f["properties"]["name"]: centroid(f["geometry"])
             for f in d["features"] if f["properties"].get("name")}
    lats = np.array([v[1] for v in named.values()])
    print(f"polygons : {len(named)} named   lat {lats.min():.2f}..{lats.max():.2f}"
          f"   {(lats > 56.5).sum()} north of 56.5N")

    print("\nScottish farms now present:")
    for want in SCOTTISH:
        hits = [n for n in named if want.lower() in n.lower()]
        print(f"  {want[:40]:42s} " + (", ".join(hits) if hits else "-- STILL MISSING --"))

    if (pts[:, 1] > 56.5).sum() == 0:
        sys.exit("\nFAIL: nothing north of 56.5N -- the bbox is still clipped")
    print("\nOK")


if __name__ == "__main__":
    main()
