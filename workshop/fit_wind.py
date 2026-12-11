# SPDX-FileCopyrightText: Contributors to PyPSA-Eur <https://github.com/pypsa/pypsa-eur>
#
# SPDX-License-Identifier: MIT
"""
Fit the wind corrections used in ``workshop/calibration.py``.

Run:  pixi run python workshop/fit_wind.py

Works on the whole 2025 network with September left out (test week), and
uses no observed prices or curtailment, only fleet-level wind statistics:

- Offshore: move capacity so that the Baltic holds its real share, then map
  the hourly capacity factor with y = c * x**b. ``c`` is set so that the
  highest model output stays at OFF_TOP, ``b`` so that the mean availability
  is OFF_MEAN (measured 0.32 after curtailment, plus room for curtailment).
- Onshore: map with y = A * (1 - exp(-x / tau)), which lifts low wind and
  flattens the peaks. ``A`` and ``tau`` keep the annual mean unchanged and
  bring hours the model has at ~0.78 down to ON_PEAK (real fleet 0.55-0.60,
  plus room for curtailment).
"""

import numpy as np
import pypsa
from scipy.optimize import brentq, fsolve

import calibration as cal

OFF_MEAN = 0.345  # 0.32 measured / ~0.93 (curtailment and redispatch)
OFF_TOP = 0.75  # fleet output at the highest model hour (wakes, outages, cable losses)
ON_PEAK = 0.62  # 0.55-0.60 measured, plus curtailment in windy hours
ON_PEAK_AT = (0.75, 0.81)  # model hours that are "about 78 %"

n = pypsa.Network("resources/de-backcast-2025/networks/backcast_2025.nc")
cal.move_offshore_to_real_seas(n)

pmp = n.generators_t.p_max_pu
keep = pmp.index.month != 9
g = n.generators[n.generators.bus.map(n.buses.country) == "DE"]


def fleet(idx, profile):
    return (profile[idx] * g.p_nom[idx]).sum(axis=1) / g.p_nom[idx].sum()


# --- offshore ---------------------------------------------------------------
off = g.index[g.carrier.str.startswith("offwind") & (g.p_nom > 0)]
x_off = pmp.loc[keep, off]
top = fleet(off, x_off).max()


def off_mean(b):
    c = OFF_TOP / top**b
    return fleet(off, c * x_off**b).mean() - OFF_MEAN


b = brentq(off_mean, 0.5, 5)
c = OFF_TOP / top**b
print(f"offshore: fleet CF before {fleet(off, x_off).mean():.3f}, top {top:.3f}")
print(f"OFFSHORE_C = {c:.4f}\nOFFSHORE_B = {b:.4f}")
print(f"  after: mean {fleet(off, c * x_off**b).mean():.3f}")

# --- onshore ----------------------------------------------------------------
on = g.index[(g.carrier == "onwind") & (g.p_nom > 0)]
x_on = pmp.loc[keep, on]
f0 = fleet(on, x_on)
peak = (f0 >= ON_PEAK_AT[0]) & (f0 < ON_PEAK_AT[1])


def resid(p):
    A, tau = p
    y = fleet(on, A * (1 - np.exp(-x_on / tau)))
    return [y.mean() - f0.mean(), y[peak].mean() - ON_PEAK]


A, tau = fsolve(resid, [0.7, 0.5])
y = fleet(on, A * (1 - np.exp(-x_on / tau)))
print(f"onshore: fleet CF before {f0.mean():.3f}, {peak.sum()} peak hours")
print(f"ONSHORE_A = {A:.4f}\nONSHORE_TAU = {tau:.4f}")
print(f"  after: mean {y.mean():.3f}, peak hours {y[peak].mean():.3f}, max {y.max():.3f}")
for q in [0.1, 0.5, 0.9, 0.99]:
    print(f"  q{q}: {f0.quantile(q):.3f} -> {y.quantile(q):.3f}")
