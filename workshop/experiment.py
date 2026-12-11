# SPDX-FileCopyrightText: Contributors to PyPSA-Eur <https://github.com/pypsa/pypsa-eur>
#
# SPDX-License-Identifier: MIT
"""
Quick sensitivity tests on the market run, outside Snakemake.

Run:  pixi run python workshop/experiment.py <name> [<name> ...]

Each named experiment is a function that changes the network after
``calibrate()``; the week is then solved like ``solve_week`` does it (market
variant only, same constraints) and the price is scored. Nothing is written
to results/. Use it to see what a change does before putting it into
calibration.py. Price only: curtailment needs the grid run as well.
"""

import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pypsa

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "workshop"))

import calibration as cal  # noqa: E402
from data.custom_extra_functionality import custom_extra_functionality  # noqa: E402
from scripts.backcast.common import week_window  # noqa: E402
from scripts.backcast.solve_week import (  # noqa: E402
    cut_week,
    drop_unused,
    merge_price_zone,
    prepare_dispatch,
)

WEEKS = ["2025-01-06", "2025-06-23"]
SOLVER = dict(solver_name="copt", solver_options={"Threads": 4, "LpMethod": 2, "Crossover": 1})


# --- experiments --------------------------------------------------------------
def base(n):
    pass


def thermal_availability(n, factor=0.85):
    """Planned and forced outages: thermal fleets available at `factor`."""
    g = n.generators
    th = g.carrier.isin(["CCGT", "OCGT", "coal", "lignite", "oil", "nuclear"])
    g.loc[th, "p_max_pu"] = g.loc[th, "p_max_pu"].clip(upper=factor)
    g.loc[th, "p_min_pu"] = g.loc[th, "p_min_pu"].clip(upper=factor)


def storage_not_cyclic(n):
    """Storage ends the window at its start level, not freely (cyclic off,
    initial = final fixed at half)."""
    su = n.storage_units
    su["cyclic_state_of_charge"] = False
    su["state_of_charge_initial"] = 0.5 * su.p_nom * su.max_hours


def water_value(month):
    """EUR/MWh: marginal cost of a CCGT (efficiency 0.55) in that month,
    fuel and CO2 included; what one MWh of stored water replaces."""
    gas = cal.monthly_fuel_prices()["gas"][month - 1]
    return (gas + 74 * 0.198) / 0.55 + 5.7


def _reservoirs(n, min_hours):
    su = n.storage_units
    return su.index[(su.carrier == "hydro") | ((su.carrier == "PHS") & (su.max_hours >= min_hours))]


def _value_reservoirs(n, min_hours):
    idx = _reservoirs(n, min_hours)
    su = n.storage_units
    su.loc[idx, "cyclic_state_of_charge"] = False
    su.loc[idx, "state_of_charge_initial"] = 0.5 * su.p_nom[idx] * su.max_hours[idx]
    n._terminal_value = (idx, water_value(n.snapshots[len(n.snapshots) // 2].month))


def water_value_hydro(n):
    _value_reservoirs(n, min_hours=1e9)  # only reservoirs without pumps


def water_value_hydro_phs48(n):
    _value_reservoirs(n, min_hours=48)  # plus pumped storage with >= 48 h


MUST_RUN_MONTHLY_GW = {  # 2024 monthly minimum of hourly output, Energy-Charts
    "lignite": [3.31, 3.38, 3.02, 2.53, 2.77, 2.63, 3.03, 2.95, 2.94, 3.95, 3.23, 2.83],
    "coal": [1.49, 1.37, 0.93, 0.61, 0.24, 0.33, 0.24, 0.27, 0.68, 0.62, 1.28, 1.05],
    "CCGT": [2.33, 3.12, 1.88, 1.79, 1.27, 1.10, 1.08, 1.12, 1.20, 1.46, 2.48, 2.40],
}


def coal_available_10gw(n):
    g = n.generators
    idx = g.bus.str.startswith("DE") & (g.carrier == "coal")
    g.loc[idx, "p_max_pu"] = 10.0e3 / g.p_nom[idx].sum()


def must_run_monthly(n):
    g = n.generators
    month = n.snapshots[len(n.snapshots) // 2].month
    for carrier, gws in MUST_RUN_MONTHLY_GW.items():
        idx = g.bus.str.startswith("DE") & (g.carrier == carrier)
        g.loc[idx, "p_min_pu"] = gws[month - 1] * 1e3 / g.p_nom[idx].sum()


def coal10_and_must_run(n):
    coal_available_10gw(n)
    must_run_monthly(n)


def phs_hours(n, hours):
    su = n.storage_units
    idx = su.carrier == "PHS"
    su.loc[idx, "max_hours"] = su.loc[idx, "max_hours"].clip(upper=hours)


def phs_max_8h(n):
    phs_hours(n, 8)


def phs_max_12h(n):
    phs_hours(n, 12)


def wind_correction_neighbours(n):
    """The German capacity-factor mapping applied to all other countries."""
    import numpy as np
    g = n.generators
    pmp = n.generators_t.p_max_pu
    nde = ~g.bus.str.startswith("DE")
    off = g.index[nde & g.carrier.str.startswith("offwind")].intersection(pmp.columns)
    on = g.index[nde & (g.carrier == "onwind")].intersection(pmp.columns)
    pmp[off] = (cal.OFFSHORE_C * pmp[off] ** cal.OFFSHORE_B).clip(0, 1)
    pmp[on] = (cal.ONSHORE_A * (1 - np.exp(-pmp[on] / cal.ONSHORE_TAU))).clip(0, 1)


def wind_correction_neighbours_onshore_only(n):
    import numpy as np
    g = n.generators
    pmp = n.generators_t.p_max_pu
    on = g.index[~g.bus.str.startswith("DE") & (g.carrier == "onwind")].intersection(pmp.columns)
    pmp[on] = (cal.ONSHORE_A * (1 - np.exp(-pmp[on] / cal.ONSHORE_TAU))).clip(0, 1)


def _rescale_eff(n, idx, new_eff):
    """Change efficiency and the fuel+CO2 part of marginal cost accordingly."""
    g = n.generators
    old = g.efficiency[idx]
    vom = 4.1 if g.carrier[idx].iloc[0] in ("lignite", "coal") else 5.744
    for gen in idx:
        e0, e1 = old[gen], new_eff[gen] if hasattr(new_eff, "__getitem__") else new_eff
        g.at[gen, "marginal_cost"] = (g.at[gen, "marginal_cost"] - vom) * e0 / e1 + vom
        if gen in n.generators_t.marginal_cost:
            n.generators_t.marginal_cost[gen] = (n.generators_t.marginal_cost[gen] - vom) * e0 / e1 + vom
        g.at[gen, "efficiency"] = e1


def lignite_eff_plus2(n):
    g = n.generators
    idx = g.index[g.bus.str.startswith("DE") & (g.carrier == "lignite")]
    _rescale_eff(n, idx, (g.efficiency[idx] + 0.02))


def ccgt_default_050(n):
    g = n.generators
    idx = g.index[g.bus.str.startswith("DE") & (g.carrier == "CCGT") & (g.efficiency.round(3) == 0.57)]
    _rescale_eff(n, idx, pd.Series(0.50, index=idx))


def lignite_and_ccgt(n):
    lignite_eff_plus2(n)
    ccgt_default_050(n)


def lignite_fuel_4(n):
    g = n.generators
    idx = g.index[g.carrier == "lignite"]
    g.loc[idx, "marginal_cost"] -= (7.9423 - 4.0) / g.efficiency[idx]


def _lignite_fuel(n, value):
    g = n.generators
    idx = g.index[g.carrier == "lignite"]
    d = (value - cal.LIGNITE_FUEL_EUR_MWH) / g.efficiency[idx]
    n.generators_t.marginal_cost[idx] += d.values


def lignite_fuel_15(n):
    _lignite_fuel(n, 1.5)


def lignite_fuel_5(n):
    _lignite_fuel(n, 5.0)


UC = {  # min stable load, min up, min down (h), start-up cost EUR/MW
    "lignite": (0.40, 8, 6, 60.0),
    "coal": (0.38, 5, 4, 60.0),
    "CCGT": (0.40, 3, 2, 40.0),
    "OCGT": (0.20, 1, 1, 20.0),
    "nuclear": (0.45, 24, 24, 100.0),
}


def unit_commitment(n):
    """Linearised unit commitment for thermal plants in all countries. The
    German must-run floors become a lower bound on output via the status."""
    g = n.generators
    n._linearized_uc = True
    for carrier, (pmin, up, down, su) in UC.items():
        idx = g.index[g.carrier == carrier]
        # must-run floors (time series) are kept by requiring at least that much online
        g.loc[idx, "committable"] = True
        g.loc[idx, "p_min_pu"] = pmin
        g.loc[idx, "min_up_time"] = up
        g.loc[idx, "min_down_time"] = down
        g.loc[idx, "start_up_cost"] = su * g.p_nom[idx]
        n.generators_t.p_min_pu = n.generators_t.p_min_pu.drop(columns=idx, errors="ignore")


def de_phs_40gwh(n):
    """German pumped storage: real storage volume ~40 GWh instead of 138."""
    su = n.storage_units
    idx = su.index[su.bus.str.startswith("DE") & (su.carrier == "PHS")]
    su.loc[idx, "max_hours"] = 40e3 / su.p_nom[idx].sum()


def de_phs_daily(n):
    """German pumped storage cycles daily: same state of charge at every
    local midnight (added as a constraint in add_terminal_value)."""
    n._phs_daily = True


def de_phs_40gwh_daily(n):
    de_phs_40gwh(n)
    de_phs_daily(n)


# How EDF offers its nuclear output. French nuclear output in 2024 held back
# below the monthly available capacity, by French day-ahead price (Energy-
# Charts): ~2 GW at any price (outages, noise of the 95th percentile), and in
# steps more as the price falls: +0.8 GW below 60, +0.5 below 40, +3.5 below
# 20 and +4.5 GW at or below 0 EUR/MWh. The rest runs almost regardless of
# price. The model offered all of it at 27 EUR/MWh and ramped it freely.
FR_NUCLEAR_ALWAYS_OFF_GW = 2.0
FR_NUCLEAR_STEPS = [(50.0, 0.8), (30.0, 0.5), (10.0, 3.5), (0.0, 4.5)]  # (offer EUR/MWh, GW)
FR_NUCLEAR_BULK_BID = -5.0


def set_french_nuclear_offers(n):
    """Replace the single French nuclear offer by the 2024 price steps.
    Call after set_french_nuclear."""
    import numpy as np
    g = n.generators
    idx = g.index[g.bus.str.startswith("FR") & (g.carrier == "nuclear")]
    p_nom = g.p_nom[idx]
    share = p_nom / p_nom.sum()
    steps_gw = sum(gw for _, gw in FR_NUCLEAR_STEPS)
    avail = n.generators_t.p_max_pu[idx].mul(p_nom).sum(axis=1) / 1e3  # GW
    bulk = (avail - FR_NUCLEAR_ALWAYS_OFF_GW - steps_gw).clip(lower=0)
    n.generators_t.p_max_pu[idx] = np.outer(bulk.values * 1e3, share.values) / p_nom.values
    g.loc[idx, "marginal_cost"] = FR_NUCLEAR_BULK_BID
    for k, (price, gw) in enumerate(FR_NUCLEAR_STEPS):
        names = idx + f" step{k}"
        n.add("Generator", names, bus=g.bus[idx].values, carrier="nuclear",
              p_nom=(gw * 1e3 * share).values, marginal_cost=price,
              efficiency=g.efficiency[idx].values)



def fr_nuclear_offers(n):
    """Not adopted: Jan 20.8 -> 22.3, Jun 14.6 -> 14.7."""
    set_french_nuclear_offers(n)


# 2024, output in hours with DE price <= 40 EUR/MWh, per month (Energy-Charts)
MUST_RUN_P10_LOW = {
    "lignite": [3.35, 3.41, 3.16, 2.76, 3.06, 2.99, 3.09, 3.05, 3.18, 3.97, 3.27, 2.94],
    "coal": [1.55, 1.98, 0.98, 0.82, 0.48, 0.52, 0.31, 0.32, 0.91, 0.87, 1.58, 1.40],
    "CCGT": [2.41, 3.43, 2.51, 1.94, 1.45, 1.16, 1.15, 1.22, 1.39, 1.63, 3.09, 2.80],
}
MUST_RUN_MEDIAN_LOW = {
    "lignite": [3.43, 3.54, 3.46, 3.32, 3.52, 3.37, 3.93, 3.48, 4.40, 5.01, 3.57, 3.64],
    "coal": [1.75, 2.52, 1.51, 1.24, 0.59, 0.68, 0.44, 0.75, 1.50, 1.69, 1.87, 2.08],
    "CCGT": [3.19, 3.79, 3.05, 2.38, 1.78, 1.44, 1.35, 1.37, 1.69, 2.33, 3.35, 3.54],
}


def _must_run_table(n, table):
    import numpy as np
    g = n.generators
    month = n.snapshots.month - 1
    for carrier, gws in table.items():
        idx = g.index[g.bus.str.startswith("DE") & (g.carrier == carrier)]
        share = np.array(gws)[month] * 1e3 / g.p_nom[idx].sum()
        n.generators_t.p_min_pu[idx] = np.tile(share[:, None], len(idx))


def must_run_p10_low(n):
    _must_run_table(n, MUST_RUN_P10_LOW)


def must_run_median_low(n):
    _must_run_table(n, MUST_RUN_MEDIAN_LOW)


GAS_MEDIAN_ALL_2024 = [7.45, 5.68, 5.40, 3.79, 3.11, 2.22, 1.94, 2.27, 2.66, 3.58, 8.27, 7.11]
HEAT_PER_EL = 1.1      # MWh heat per MWh electricity of a gas CHP plant
BOILER_EFF = 0.9       # heat that the CHP replaces comes from a gas boiler


def gas_chp_heat_credit(n, floors=MUST_RUN_MEDIAN_LOW):
    """Median-at-low-price floors plus a heat-led CHP part of German gas,
    offered at CCGT cost minus the heat credit."""
    import numpy as np
    _must_run_table(n, floors)
    g = n.generators
    month = n.snapshots.month - 1
    idx = g.index[g.bus.str.startswith("DE") & (g.carrier == "CCGT") & (g.p_nom > 0)]
    share = g.p_nom[idx] / g.p_nom[idx].sum()
    chp_gw = np.clip(np.array(GAS_MEDIAN_ALL_2024)[month] - np.array(floors["CCGT"])[month], 0, None)
    gas = np.array(cal.monthly_fuel_prices()["gas"])[month]
    credit = HEAT_PER_EL * gas / BOILER_EFF
    mc_ccgt = n.generators_t.marginal_cost[idx]
    names = idx + " chp"
    cap = chp_gw.max() * 1e3 * share
    n.add("Generator", names, bus=g.bus[idx].values, carrier="CCGT", p_nom=cap.values,
          efficiency=g.efficiency[idx].values, marginal_cost=0.0)
    n.generators_t.p_max_pu[names] = np.outer(chp_gw / chp_gw.max(), np.ones(len(idx)))
    n.generators_t.marginal_cost[names] = (mc_ccgt.values - credit[:, None])
    # remove the CHP part from the ordinary gas plants (n.add replaced the table)
    g = n.generators
    g.loc[idx, "p_nom"] -= cap.values
    n.generators_t.p_min_pu[idx] = n.generators_t.p_min_pu[idx] * (g.p_nom[idx] + cap.values) / g.p_nom[idx]


EXPERIMENTS = {f.__name__: f for f in [base, must_run_p10_low, must_run_median_low, gas_chp_heat_credit, fr_nuclear_offers, de_phs_40gwh, de_phs_daily, de_phs_40gwh_daily, unit_commitment, lignite_fuel_15, lignite_fuel_5, lignite_eff_plus2, ccgt_default_050,
                                        lignite_and_ccgt, lignite_fuel_4, wind_correction_neighbours,
                                        wind_correction_neighbours_onshore_only, phs_max_8h, phs_max_12h, thermal_availability, storage_not_cyclic,
                                        water_value_hydro, water_value_hydro_phs48,
                                        coal_available_10gw, must_run_monthly, coal10_and_must_run]}


def add_terminal_value(n, snapshots):
    """Objective credit for water left at the end: - value * SOC(last hour).
    Also the daily-cycle constraint of de_phs_daily."""
    if getattr(n, "_phs_daily", False):
        su = n.storage_units
        idx = list(su.index[su.bus.str.startswith("DE") & (su.carrier == "PHS")])
        soc = n.model.variables["StorageUnit-state_of_charge"]
        dim = [d for d in soc.dims if d != "snapshot"][0]
        local = pd.DatetimeIndex(snapshots).tz_localize("UTC").tz_convert("Europe/Berlin")
        mids = [t for t, l in zip(snapshots, local) if l.hour == 23]
        for a, b in zip(mids[:-1], mids[1:]):
            n.model.add_constraints(soc.sel({"snapshot": b, dim: idx}) - soc.sel({"snapshot": a, dim: idx}) == 0,
                                    name=f"phs-daily-{b}")
    tv = getattr(n, "_terminal_value", None)
    if tv is None:
        return
    idx, value = tv
    soc = n.model.variables["StorageUnit-state_of_charge"]
    dim = [d for d in soc.dims if d != "snapshot"][0]
    last = soc.sel({"snapshot": snapshots[-1], dim: list(idx)})
    n.model.objective = n.model.objective - value * last.sum()


def run(name, week):
    n = pypsa.Network(ROOT / "resources/de-backcast-2025/networks/backcast_2025.nc")
    cut_week(n, week, 2, "Europe/Berlin")
    prepare_dispatch(n, 4000)
    cal.calibrate(n, "market", {})
    EXPERIMENTS[name](n)
    drop_unused(n)
    merge_price_zone(n, ["DE", "LU"])
    class Wildcards(dict):
        __getattr__ = dict.__getitem__

    sm = SimpleNamespace(wildcards=Wildcards(week=week), output=[str(ROOT / f"/tmp/exp/{week}/x.nc")])
    n.optimize(
        extra_functionality=lambda n, s: (custom_extra_functionality(n, s, sm),
                                          add_terminal_value(n, s)),
        transmission_losses=2,
        linearized_unit_commitment=getattr(n, "_linearized_uc", False),
        **SOLVER,
    )
    _, start, end = week_window(week, 2, "Europe/Berlin")
    buses = n.buses.index[n.buses.country.isin(["DE", "LU"]) & (n.buses.carrier == "AC")]
    price = n.buses_t.marginal_price[buses].mean(axis=1).loc[start : end - pd.Timedelta("1h")]
    obs = pd.read_csv(ROOT / f"data/backcast/observed/{week}.csv", index_col=0, parse_dates=True)
    obs = obs.price_eur_mwh.reindex(price.index)
    return {
        "experiment": name,
        "week": week,
        "mae": (price - obs).abs().mean(),
        "bias": (price - obs).mean(),
        "corr": price.corr(obs),
        "std_model": price.std(),
        "std_obs": obs.std(),
        "neg_h": int((price < 0).sum()),
    }


if __name__ == "__main__":
    rows = [run(name, w) for name in sys.argv[1:] or ["base"] for w in WEEKS]
    print(pd.DataFrame(rows).round(2).to_string(index=False))
