# SPDX-FileCopyrightText: Contributors to PyPSA-Eur <https://github.com/pypsa/pypsa-eur>
#
# SPDX-License-Identifier: MIT
"""
Efficiency classes of German gas plants per node, from the plant database.

Run:  pixi run python workshop/fit_gas_efficiency.py

PyPSA-Eur fills missing plant efficiencies with the value of a new plant from
the cost data (CCGT 0.57) and then merges all gas plants of a node into one
generator with their capacity-weighted mean efficiency. For Germany 11.7 of
30.7 GW of CCGT have no efficiency, 5.5 GW of them built before 1990. Both
steps make the gas merit order far flatter than the real fleet.

Here:
1. Missing CCGT efficiencies are filled with the capacity-weighted mean of
   CCGT plants in the same database built in the same decade (decades with
   less than 0.5 GW of data are pooled with their neighbours by a linear fit
   on the commissioning year). OCGT keep their value: most of the missing
   ones were built after 2010, where the cost data value (0.40) fits.
2. Plants of each node and technology are put into efficiency classes and
   each class gets its capacity share and weighted efficiency.

Uses the plant database only, no prices or generation. Writes
data/backcast/gas_efficiency_classes_DE.csv, read by calibrate().
"""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BINS = [0, 0.45, 0.52, 1]  # efficiency classes: old, middle, modern
CCGT_NEW = 0.57  # cost data value used by PyPSA-Eur for missing CCGT

p = pd.read_csv(ROOT / "resources/de-backcast-2025/powerplants.csv", index_col=0)
d = p[(p.Country == "DE") & (p.Fueltype == "Natural Gas")].copy()

ccgt = d.Technology == "CCGT"
known = ccgt & d.Efficiency.notna() & d.DateIn.notna()
k = d[known]
# capacity-weighted linear fit on commissioning year, used for thin decades
slope, intercept = np.polyfit(k.DateIn, k.Efficiency, 1, w=np.sqrt(k.Capacity))
dec = (k.DateIn // 10 * 10)
by_dec = k.groupby(dec).apply(
    lambda x: pd.Series({"gw": x.Capacity.sum() / 1e3, "eff": np.average(x.Efficiency, weights=x.Capacity)})
)


def estimate(year: float) -> float:
    if np.isnan(year) or year >= 2020:
        return CCGT_NEW  # recent plants: the new-build value is right
    dd = year // 10 * 10
    if dd in by_dec.index and by_dec.at[dd, "gw"] >= 0.5:
        return by_dec.at[dd, "eff"]
    return float(np.clip(intercept + slope * year, 0.35, CCGT_NEW))


miss = ccgt & d.Efficiency.isna()
d.loc[miss, "Efficiency"] = d.loc[miss, "DateIn"].map(estimate)
d.loc[~ccgt & d.Efficiency.isna(), "Efficiency"] = 0.405  # OCGT: cost data value
d["cls"] = pd.cut(d.Efficiency, BINS, labels=False, right=False)

rows = []
for (bus, tech), x in d.groupby(["bus", "Technology"]):
    tot = x.Capacity.sum()
    for c, y in x.groupby("cls"):
        rows.append({
            "bus": bus, "carrier": tech, "cls": int(c),
            "share": y.Capacity.sum() / tot,
            "efficiency": np.average(y.Efficiency, weights=y.Capacity),
        })
out = pd.DataFrame(rows)
fn = ROOT / "data/backcast/gas_efficiency_classes_DE.csv"
out.round(4).to_csv(fn, index=False)

print("CCGT efficiency by decade (plants with data):")
print(by_dec.round(2).T.to_string())
print(f"linear fit: eff = {intercept:.3f} + {slope:.5f} * year")
print(f"filled {d.Capacity[miss].sum() / 1e3:.1f} GW of CCGT")
for t in ["CCGT", "OCGT"]:
    x = d[d.Technology == t]
    print(f"{t}: {x.Capacity.sum() / 1e3:.1f} GW, weighted efficiency {np.average(x.Efficiency, weights=x.Capacity):.3f}",
          (x.groupby("cls").Capacity.sum() / 1e3).round(1).to_dict())
print("wrote", fn.relative_to(ROOT))
