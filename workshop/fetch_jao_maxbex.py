# SPDX-FileCopyrightText: Contributors to PyPSA-Eur <https://github.com/pypsa/pypsa-eur>
#
# SPDX-License-Identifier: MIT
"""
Download the Core flow-based maximum bilateral exchanges (MaxBex) for a week.

Run:  pixi run python workshop/fetch_jao_maxbex.py 2025-01-06

JAO Publication Tool, Core day-ahead, ``maxExchanges``: for every hour and
every Core border the largest exchange from one zone to the other that the
flow-based domain allows (all other exchanges at zero). Published before the
day-ahead auction, so allowed for any week, the test week included. Only the
limits are fetched, never realised exchanges or flows.

Writes data/backcast/jao/maxBex_<monday>.csv (hourly, UTC, MW) covering the
week and two lead-in days, one column per direction, e.g. ``DE_PL`` = largest
exchange from DE-LU to PL.
"""

import json
import sys
import urllib.request
from pathlib import Path

import pandas as pd

URL = "https://publicationtool.jao.eu/core/api/data/maxExchanges?FromUtc={a}T00:00:00.000Z&ToUtc={b}T00:00:00.000Z"
ROOT = Path(__file__).resolve().parents[1]

week = pd.Timestamp(sys.argv[1])
days = pd.date_range(week - pd.Timedelta(days=3), week + pd.Timedelta(days=8), freq="D")
rows = []
for a, b in zip(days[:-1], days[1:]):
    with urllib.request.urlopen(URL.format(a=a.date(), b=b.date()), timeout=120) as r:
        rows += json.load(r)["data"]

d = pd.DataFrame(rows)
d.index = pd.to_datetime(d.dateTimeUtc).dt.tz_localize(None).rename("time_utc")
d = d[~d.index.duplicated()].sort_index()
cols = [c for c in d.columns if c.startswith("border_") and c.count("_") == 2 and d[c].notna().any()]
d = d[cols].rename(columns=lambda c: c.removeprefix("border_"))
out = ROOT / f"data/backcast/jao/maxBex_{week.date()}.csv"
out.parent.mkdir(parents=True, exist_ok=True)
d.to_csv(out)
print(out, len(d), "hours", d.index[0], d.index[-1])
