# SPDX-FileCopyrightText: Contributors to PyPSA-Eur <https://github.com/pypsa/pypsa-eur>
#
# SPDX-License-Identifier: MIT
"""
Your calibration of the 2025 backcast.

``calibrate`` is called by ``scripts/backcast/solve_week.py`` for every week
and for both variants, after the week has been cut out of the 2025 network and
before it is solved. Change the network ``n`` in place. The baseline does
nothing here.

Your predictions for the test week (15 to 21 September 2025) are made with
this function too, so write changes that hold for any week of 2025. Changes
tuned to the observed prices or curtailment of the two training weeks fit
those weeks and not the test week.

Changes that need the full workflow (for example another number of nodes) go
into a config file instead; see workshop/BACKCAST.md.
"""

import numpy as np
import pypsa

# --- Wind -------------------------------------------------------------------
# Parameters fitted by workshop/fit_wind.py on 2025 without September, from
# fleet statistics only (no observed prices or curtailment).

# German offshore nodes whose offshore region lies in the Baltic Sea (region
# centroids east of Schleswig-Holstein's west coast); the rest is North Sea.
BALTIC_NODES = [f"DE0 {i}AC" for i in (3, 7, 23, 35, 37, 54, 62, 86, 90, 99)]
# Offshore wind in operation in the German Baltic, 2025 (Baltic 1 and 2,
# Wikinger, Arkona, Baltic Eagle; Deutsche WindGuard statistics). The model
# spreads the national total by near-shore potential and puts 7.4 of 9.5 GW
# there.
BALTIC_MW = 1850.0

OFFSHORE_C = 0.9597
OFFSHORE_B = 2.0278
ONSHORE_A = 1.0088
ONSHORE_TAU = 0.7736


def move_offshore_to_real_seas(n: pypsa.Network) -> None:
    """Rescale German offshore capacity so the Baltic holds BALTIC_MW, the
    North Sea the rest; the split between nodes within a sea is kept."""
    g = n.generators
    off = g.carrier.str.startswith("offwind") & (g.bus.str.startswith("DE")) & (g.p_nom > 0)
    baltic = off & g.bus.isin(BALTIC_NODES)
    north = off & ~baltic
    total = g.p_nom[off].sum()
    g.loc[baltic, "p_nom"] *= BALTIC_MW / g.p_nom[baltic].sum()
    g.loc[north, "p_nom"] *= (total - BALTIC_MW) / g.p_nom[north].sum()


def correct_wind_profiles(n: pypsa.Network) -> None:
    """Map the model's hourly capacity factors onto fleet-like curves.

    Offshore: y = c * x**b, removes the wake and availability losses the flat
    wake factor misses (largest at moderate wind). Onshore: y = A * (1 -
    exp(-x / tau)), same annual mean, fewer extreme peaks, a bit more at low
    wind, as a fleet of mixed turbines over varied terrain delivers.
    """
    g = n.generators
    pmp = n.generators_t.p_max_pu
    de = g.bus.str.startswith("DE")
    off = g.index[de & g.carrier.str.startswith("offwind")].intersection(pmp.columns)
    on = g.index[de & (g.carrier == "onwind")].intersection(pmp.columns)
    pmp[off] = (OFFSHORE_C * pmp[off] ** OFFSHORE_B).clip(0, 1)
    pmp[on] = (ONSHORE_A * (1 - np.exp(-pmp[on] / ONSHORE_TAU))).clip(0, 1)


def calibrate(n: pypsa.Network, variant: str, config: dict) -> None:
    """
    Adjust the network before it is solved.

    Parameters
    ----------
    n : pypsa.Network
        One week of 2025 plus lead-in days, hourly, fleet and grid fixed.
    variant : str
        "grid" (all line limits) or "market" (Germany and Luxembourg will be
        merged into one price zone right after this function returns).
    config : dict
        The full workflow configuration.
    """
    move_offshore_to_real_seas(n)
    correct_wind_profiles(n)

    # Examples (remove the comment sign to try one):
    #
    # Gas price of 2025 instead of the model's default assumption:
    # gas = n.generators.carrier.isin(["CCGT", "OCGT"])
    # n.generators.loc[gas, "marginal_cost"] += (36.0 - 42.9) / n.generators.efficiency[gas]
    #
    # Let lines be loaded to 100 % instead of 70 %:
    # n.lines.s_max_pu = 1.0
