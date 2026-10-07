"""Download the turbine and plant layers from Overpass and write them as GeoJSON.

Replaces the overpass-turbo browser step. The two layers are unrelated in OSM --
turbines carry no farm name, plants carry no turbine list -- so extract_turbines.py
joins them by point-in-polygon.

OSM is mutable: re-running returns a different snapshot, so the outputs are tracked
in git rather than rebuilt as part of the pipeline.
"""

import json
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
API = "https://overpass-api.de/api/interpreter"
UA = "HyghWind/0.1 (research; aaronvanpoecke@gmail.com)"

# South, west, north, east. Covers every farm (-6..3.1E, 50.6..58.2N) with margin.
# Do NOT widen the longitude to the full CERRA domain: -11..10 pulls in the dense
# onshore fleets of France, Belgium and Germany and the public instance times out.
BBOX = "49.0,-8.0,61.0,4.0"
TIMEOUT = 600

QUERIES = {
    "UKWindfarms.geojson": f"""[out:json][timeout:{TIMEOUT}];
(
  node["power"="generator"]["generator:source"="wind"]({BBOX});
  way ["power"="generator"]["generator:source"="wind"]({BBOX});
);
out center;""",
    "UKPolygoncoordinates.geojson": f"""[out:json][timeout:{TIMEOUT}];
(
  way     ["power"="plant"]["plant:source"="wind"]({BBOX});
  relation["power"="plant"]["plant:source"="wind"]({BBOX});
);
out geom;""",
}


def query(ql):
    req = urllib.request.Request(
        API, data=urllib.parse.urlencode({"data": ql}).encode(), headers={"User-Agent": UA}
    )
    with urllib.request.urlopen(req, timeout=TIMEOUT + 60) as r:
        return json.load(r)["elements"]


def as_point(x):
    lon = x.get("lon") or x["center"]["lon"]
    lat = x.get("lat") or x["center"]["lat"]
    return {"type": "Point", "coordinates": [lon, lat]}


def as_area(x):
    def ring(g):
        r = [[p["lon"], p["lat"]] for p in g]
        return r if r[0] == r[-1] else r + [r[0]]

    if x["type"] == "way" and x.get("geometry"):
        return {"type": "Polygon", "coordinates": [ring(x["geometry"])]}
    outers = [ring(m["geometry"]) for m in x.get("members", [])
              if m.get("role") == "outer" and m.get("geometry")]
    # relations without an outer ring are OSM site relations, which group turbines
    # by membership and draw no boundary; they are not plant footprints.
    return {"type": "MultiPolygon", "coordinates": [[r] for r in outers]} if outers else None


def main():
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    for name, ql in QUERIES.items():
        print(f"{name} ...", flush=True)
        elements = query(ql)
        build = as_point if "Windfarms" in name else as_area
        feats = []
        for x in elements:
            g = build(x)
            if g is None:
                continue
            feats.append({"type": "Feature", "id": f"{x['type']}/{x['id']}",
                          "properties": {"@id": f"{x['type']}/{x['id']}", **x.get("tags", {})},
                          "geometry": g})
        out = {"type": "FeatureCollection", "generator": "HyghWind power/osm/fetch.py",
               "copyright": "The data included in this document is from www.openstreetmap.org. "
                            "The data is made available under ODbL.",
               "timestamp": stamp, "features": feats}
        (HERE / name).write_text(json.dumps(out))
        print(f"  {len(elements)} elements -> {len(feats)} features")


if __name__ == "__main__":
    main()
