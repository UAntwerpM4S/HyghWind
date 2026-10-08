"""Combine the UK and Belgian observations into one 3-hourly mean-MW file.

The UK series (Nost 2025, Dryad doi:10.5061/dryad.w6m905qzk) is MWh accumulated per
half hour, stamped at the END of each half hour. Six of those sum to a 3-hour total;
dividing by 3 gives mean MW. Belgium arrives already 3-hourly from ENTSO-E but labelled
by the window START, so its index shifts +3h to match.

CONVENTION: the value at t is the mean power over [t-3h, t). Model valid time therefore
equals observation label and no window offset is needed anywhere downstream.

Observations outside each UK farm's full-capacity period are masked -- sustained derating
is not forecastable from the atmospheric state. The periods are the "Period" column of
Nost (2025) S1 Table, verbatim.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
UK_DIR = HERE / "observations" / "uk"
BE_DIR = HERE / "observations" / "be"
OUT = HERE / "observations_3H.csv"

# Nost (2025) S1 Table, "Period". Non-contiguous entries are his, not typos.
ALLOWED_YEARS = {
    "Aberdeen": [2020],
    "Barrow": [2021, 2022],
    "Beatrice": [2020, 2021, 2022, 2023],
    "BurboBank": [2020, 2021, 2022, 2023],
    "BurboBankExtension": [2020, 2021, 2022, 2023],
    "Dudgeon": [2020, 2021, 2022, 2023],
    "EastAngliaOne": [2021, 2023],
    "Galloper": [2021, 2022, 2023],
    "GreaterGabbard": [2020, 2021, 2022, 2023],
    "GunfleetSands": [2020, 2021, 2022, 2023],
    "GwyntyMor": [2020, 2022, 2023],
    "HornseaOne": [2021, 2022, 2023],
    "HornseaTwo": [2023, 2024],
    "HumberGateway": [2020, 2021, 2022, 2023],
    "HywindScotland": [2020, 2021, 2022, 2023],
    "Kincardine": [2020, 2021, 2022, 2023],
    "Lincs": [2020, 2021, 2022, 2023],
    "LondonArray": [2020, 2021, 2022, 2023],
    "MorayEast": [2022, 2023, 2024],
    "Ormonde": [2020],
    "RaceBank": [2020, 2021, 2022, 2023],
    "Rampion": [2021, 2022, 2023],
    "RobinRigg": [2020, 2021, 2022, 2023],
    "Seagreen": [2023, 2024],
    "SheringhamShoals": [2022, 2023],
    "TritonKnoll": [2023, 2024],
    "Walney1": [2020, 2021, 2022, 2023],
    "Walney2": [2020, 2021, 2022, 2023],
    "WalneyExtension": [2020, 2021, 2022, 2023],
    "WestOfDuddonSands": [2020, 2021, 2022, 2023],
    "WestermostRough": [2020, 2021, 2022, 2023],
}

# Commissioning dates; earlier timestamps are not real observations.
BELGIUM_STARTS = {
    "Northwester 2": "2020-01-12 00:00",
    "Mermaid Offshore WP": "2020-07-01 06:00",
    "Seastar Offshore WP": "2020-09-08 12:00",
}


def aggregate_uk(path):
    """Half-hourly MWh stamped at the window end -> 3-hourly mean MW, same convention.

    Some Dryad files repeat a block of rows verbatim (BurboBank has 2020-06-30 to
    2021-01-01 twice). Summing those would double the farm's power for that period,
    so exact duplicates are dropped before aggregating.
    """
    d = pd.read_csv(path, header=None, names=["time", "mwh"], parse_dates=["time"])
    n_dup = int(d.duplicated().sum())
    d = d.drop_duplicates()
    if d.time.duplicated().any():
        raise SystemExit(f"{path.name}: repeated timestamps with differing values")
    s = d.set_index("time")["mwh"].clip(lower=0.0)
    g = s.resample("3h", label="right", closed="right")
    return (g.sum() / 3.0).where(g.count() == 6), n_dup


def main():
    files = sorted(p for p in UK_DIR.glob("*.csv") if not p.name.startswith("."))
    if not files:
        raise SystemExit(f"no UK observations in {UK_DIR}\n"
                         f"download doi:10.5061/dryad.w6m905qzk into that directory")
    be_files = sorted(BE_DIR.glob("BE_offshore_per_unit_3H_meanMW*.csv"))
    if not be_files:
        raise SystemExit(f"no Belgian observations in {BE_DIR}\n"
                         f"expected BE_offshore_per_unit_3H_meanMW*.csv -- 3-hourly means of "
                         f"ENTSO-E actual generation per production unit")

    unknown = [p.stem for p in files if p.stem not in ALLOWED_YEARS]
    if unknown:
        raise SystemExit(f"no ALLOWED_YEARS entry for {unknown} -- masking would be skipped silently")

    print(f"UK: {len(files)} farms from {UK_DIR}")
    uk, partial, dups = {}, {}, {}
    for p in files:
        s, n_dup = aggregate_uk(p)
        if n_dup:
            dups[p.stem] = n_dup
        partial[p.stem] = int(s.isna().sum())
        uk[p.stem] = s.where(s.index.year.isin(ALLOWED_YEARS[p.stem]))
    uk = pd.DataFrame(uk)
    uk.index = uk.index.tz_localize("UTC")

    be = pd.read_csv(be_files[0], index_col=0, parse_dates=True)
    be.index = be.index + pd.Timedelta(hours=3)        # start-labelled -> end-labelled
    for col, start in BELGIUM_STARTS.items():
        be.loc[be.index < pd.Timestamp(start, tz="UTC") + pd.Timedelta(hours=3), col] = np.nan
    print(f"BE: {be.shape[1]} farms from {be_files[0].name}, shifted +3h to the end-label convention")

    out = be.join(uk, how="outer")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT)

    print(f"\n{out.shape[0]} steps x {out.shape[1]} farms"
          f"   {out.index[0]} -> {out.index[-1]}")
    print(f"wrote {OUT}")

    if dups:
        print("\nexact duplicate rows dropped (repeated blocks in the source files):")
        for k, v in sorted(dups.items(), key=lambda x: -x[1]):
            print(f"  {k:20s} {v:6d}")

    bad = {k: v for k, v in partial.items() if v}
    if bad:
        print(f"\nincomplete 3h windows dropped (fewer than six half-hours):")
        for k, v in sorted(bad.items(), key=lambda x: -x[1])[:8]:
            print(f"  {k:20s} {v:6d}")

    print("\nvalid fraction per farm, over its allowed period:")
    for c in out.columns:
        s = out[c]
        yrs = ALLOWED_YEARS.get(c)
        win = s[s.index.year.isin(yrs)] if yrs else s
        print(f"  {c:34s} {100 * win.notna().mean():5.1f}%  ({win.notna().sum():5d} steps)")


if __name__ == "__main__":
    main()
