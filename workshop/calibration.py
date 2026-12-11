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

from pathlib import Path

import numpy as np
import pandas as pd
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


# North Sea landing points. HelWin 1 (576 MW), HelWin 2 (690 MW) and SylWin 1
# (864 MW) land at Buettel in Schleswig-Holstein (node DE0 44AC); all other
# North Sea connections (DolWin, BorWin, Riffgat, Nordergruende) land in
# western Lower Saxony (Diele, Doerpen, Emden, Inhausen: DE0 36AC, DE0 18AC).
# Scaling the model's own split put 6.7 of 7.6 GW on DE0 36AC and only
# 0.7 GW at Buettel.
# Tested and kept OFF (handed-in state): price unchanged, curtailment Jan
# 180 -> 127 GWh (MAE 21.3 -> 27.8), Jun 320 -> 272 GWh (18.1 -> 16.6). The
# Buettel node absorbs the 2.1 GW almost without congestion, while the real
# west coast of Schleswig-Holstein is among the most congested regions, so
# the grid there is likely too strong in the model; fix both together.
NORTH_SEA_LANDING_POINTS = False
NORTH_SEA_NODE_MW = {"DE0 44AC": 2130.0} if NORTH_SEA_LANDING_POINTS else {}


# Installed wind and solar in Germany grew during 2025 (solar 100.8 -> 118.2
# GW, onshore 63.6 -> 68.2, offshore 9.2 -> 9.7; Energy-Charts,
# data/backcast/fleet_2025_reference.csv). The fleet is scaled to the mean of
# both ends; here it is moved to the date of the week, linear over the year.
FLEET_REFERENCE_CSV = Path(__file__).resolve().parents[1] / "data/backcast/fleet_2025_reference.csv"
RES_GROWTH_CARRIERS = {
    "solar": ["solar", "solar-hsat"],
    "onwind": ["onwind"],
    "offwind": ["offwind-ac", "offwind-dc", "offwind-float"],
}


# Tested and kept OFF: with the daily PHS cycle, price MAE Jan 13.5 -> 12.5,
# Jun 14.6 -> 14.6, but curtailment MAE Jan 20.9 -> 26.1, Jun 17.5 -> 18.0
# GWh/day. Less onshore wind in January means less congestion, which shows
# that the model grid in the north is too strong (6 Jan: 65 of 81 GWh of
# model curtailment at one node, DE0 36AC; onshore wind barely curtailed
# while measured curtailment rises with it). Test again once that is fixed.
SCALE_RES_TO_WEEK = False


def scale_res_to_week(n: pypsa.Network) -> None:
    ref = pd.read_csv(FLEET_REFERENCE_CSV).query("country == 'DE'").set_index("group")
    mid = n.snapshots[len(n.snapshots) // 2]
    frac = (mid - pd.Timestamp("2024-12-31 00:00")) / pd.Timedelta(days=365)
    g = n.generators
    de = g.bus.str.startswith("DE")
    for group, carriers in RES_GROWTH_CARRIERS.items():
        r = ref.loc[group]
        target = r.gw_end_2024 + frac * (r.gw_end_2025 - r.gw_end_2024)
        idx = de & g.carrier.isin(carriers)
        g.loc[idx, "p_nom"] *= target / r.gw_mid_2025


def move_offshore_to_real_seas(n: pypsa.Network) -> None:
    """Rescale German offshore capacity so the Baltic holds BALTIC_MW and the
    North Sea the rest; in the North Sea the nodes in NORTH_SEA_NODE_MW get
    their landing capacity and the other North Sea nodes share the rest in
    their previous proportions."""
    g = n.generators
    off = g.carrier.str.startswith("offwind") & (g.bus.str.startswith("DE")) & (g.p_nom > 0)
    baltic = off & g.bus.isin(BALTIC_NODES)
    north = off & ~baltic
    total = g.p_nom[off].sum()
    g.loc[baltic, "p_nom"] *= BALTIC_MW / g.p_nom[baltic].sum()
    north_total = total - BALTIC_MW
    fixed = 0.0
    for node, mw in NORTH_SEA_NODE_MW.items():
        idx = north & (g.bus == node)
        if g.p_nom[idx].sum() > 0:
            g.loc[idx, "p_nom"] *= mw / g.p_nom[idx].sum()
            fixed += mw
    rest = north & ~g.bus.isin(list(NORTH_SEA_NODE_MW))
    g.loc[rest, "p_nom"] *= (north_total - fixed) / g.p_nom[rest].sum()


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


# --- Fuel prices ------------------------------------------------------------
# Monthly averages of 2025 in nominal USD, World Bank Pink Sheet
# (data/worldbank_commodity_prices/archive/jan-2026/CMO-Historical-Data-Monthly.xlsx),
# converted with the monthly ECB reference rate. Fuel prices are known before
# the day-ahead auction, so the month of the test week is allowed.
# Gas: "Natural gas, Europe" (TTF), $/MMBtu. Coal: "Coal, South African"
# (6000 kcal/kg, FOB Richards Bay, a proxy for API2 without freight), $/t.
# Oil: Brent, $/bbl. Lignite is not traded and keeps the cost data value.
WB_GAS_USD_MMBTU = [14.66, 15.34, 13.24, 11.59, 11.66, 12.37, 11.62, 11.15, 11.12, 10.89, 10.42, 9.48]
WB_COAL_USD_T = [103.28, 100.41, 97.99, 95.56, 94.33, 93.78, 93.64, 93.29, 92.27, 91.58, 91.55, 90.88]
WB_BRENT_USD_BBL = [79.21, 75.16, 72.57, 67.74, 64.21, 71.45, 70.95, 68.20, 67.95, 64.65, 63.61, 62.72]
ECB_USD_PER_EUR = [1.0354, 1.0413, 1.0807, 1.1214, 1.1278, 1.1516, 1.1677, 1.1631, 1.1732, 1.1630, 1.1560, 1.1709]
# EU ETS: monthly mean of the primary auction prices of 2025, EUR/t
# (data/instrat_co2_prices/primary/unknown/prices_eu_ets_all.csv). The
# network was built with a flat 74 EUR/t.
ETS_EUR_T = [75.9, 75.7, 68.8, 64.2, 70.5, 72.1, 70.0, 71.0, 75.5, 77.9, 80.7, 82.7]
MODEL_CO2_EUR_T = 74.0
CO2_T_PER_MWH_TH = {"CCGT": 0.198, "OCGT": 0.198, "coal": 0.3361, "lignite": 0.4069, "oil": 0.2571}
MWH_PER_MMBTU = 0.293071
MWH_PER_T_COAL = 6.978  # 6000 kcal/kg
MWH_PER_BBL = 1.70

# Fuel prices of the cost data the network was built with, EUR/MWh thermal
# (resources/de-backcast-2025/costs_2025_processed.csv).
MODEL_FUEL_EUR_MWH = {"gas": 42.9003, "coal": 7.8202, "oil": 43.0008}
FUEL_OF_CARRIER = {"CCGT": "gas", "OCGT": "gas", "coal": "coal", "oil": "oil"}
# Lignite is not traded; the cost data's 7.94 EUR/MWh_th is close to the full
# mining cost (~6.2, EWI 2020). Dispatch depends on the short-run cost:
# 1.5 (EWI 2020; Grimm/Zöttl 2025) to 5 (ElCom); Öko-Institut (2014) 3.1.
MODEL_LIGNITE_FUEL = 7.9423
LIGNITE_FUEL_EUR_MWH = 3.1


# German gas plants by efficiency class. PyPSA-Eur fills missing plant
# efficiencies with the new-build value (CCGT 0.57; 11.7 of 30.7 GW German
# CCGT have none, 5.5 GW of them built before 1990) and merges each node's
# plants into one generator at their mean efficiency, which makes the gas
# merit order flat (20 GW between 118 and 126 EUR/MWh in January).
# workshop/fit_gas_efficiency.py fills the gaps by commissioning decade from
# the same plant database and splits each node into up to three classes.
GAS_CLASSES_CSV = Path(__file__).resolve().parents[1] / "data/backcast/gas_efficiency_classes_DE.csv"
GAS_VOM = {"CCGT": 5.744, "OCGT": 6.0111}  # EUR/MWh, costs_2025_processed.csv


def split_gas_by_efficiency(n: pypsa.Network) -> None:
    """Replace each German CCGT/OCGT generator by one per efficiency class.

    The fuel and CO2 part of the marginal cost is scaled by the ratio of the
    efficiencies; run before set_fuel_prices and set_must_run, which then
    treat the new generators like any other of their carrier."""
    cls = pd.read_csv(GAS_CLASSES_CSV)
    g = n.generators
    rows = []
    for (bus, carrier), x in cls.groupby(["bus", "carrier"]):
        gen = f"{bus} {carrier}"
        if gen not in g.index or g.at[gen, "p_nom"] <= 0:
            continue
        old = g.loc[gen]
        vom = GAS_VOM[carrier]
        for c in x.itertuples():
            new = old.copy()
            new.name = f"{gen} e{c.cls}"
            new["p_nom"] = old.p_nom * c.share
            new["efficiency"] = c.efficiency
            new["marginal_cost"] = vom + (old.marginal_cost - vom) * old.efficiency / c.efficiency
            rows.append(new)
        n.remove("Generator", gen)
    new = pd.DataFrame(rows)
    n.add("Generator", new.index, **{k: new[k].values for k in
          ["bus", "carrier", "p_nom", "efficiency", "marginal_cost", "p_max_pu", "p_min_pu",
           "build_year", "lifetime", "p_nom_extendable", "capital_cost"]})


def monthly_fuel_prices() -> dict[str, list[float]]:
    """EUR/MWh thermal per month of 2025."""
    fx = ECB_USD_PER_EUR
    return {
        "gas": [p / MWH_PER_MMBTU / r for p, r in zip(WB_GAS_USD_MMBTU, fx)],
        "coal": [p / MWH_PER_T_COAL / r for p, r in zip(WB_COAL_USD_T, fx)],
        "oil": [p / MWH_PER_BBL / r for p, r in zip(WB_BRENT_USD_BBL, fx)],
    }


def set_fuel_prices(n: pypsa.Network) -> None:
    """Replace the flat fuel and CO2 prices in the marginal cost of gas, coal,
    oil and lignite plants (all countries) by the 2025 monthly price of each
    snapshot (lignite: CO2 only, its fuel is not traded)."""
    g = n.generators
    prices = monthly_fuel_prices()
    month = n.snapshots.month - 1
    mc = {}
    co2_delta = np.array(ETS_EUR_T)[month] - MODEL_CO2_EUR_T
    for carrier, intensity in CO2_T_PER_MWH_TH.items():
        idx = g.index[g.carrier == carrier]
        fuel = FUEL_OF_CARRIER.get(carrier)
        delta = co2_delta * intensity
        if carrier == "lignite":
            delta = delta + LIGNITE_FUEL_EUR_MWH - MODEL_LIGNITE_FUEL
        if fuel is not None:
            delta = delta + np.array(prices[fuel])[month] - MODEL_FUEL_EUR_MWH[fuel]
        for gen in idx:
            mc[gen] = g.at[gen, "marginal_cost"] + delta / g.at[gen, "efficiency"]
    mc = pd.DataFrame(mc, index=n.snapshots)
    old = n.generators_t.marginal_cost.drop(columns=mc.columns, errors="ignore")
    n.generators_t.marginal_cost = pd.concat([old.reindex(n.snapshots), mc], axis=1)


# --- Biomass and waste ------------------------------------------------------
# German net generation 2024 (Energy-Charts public_power, hourly), GW:
#   biomass min 3.29, mean 4.22, max 5.18 (37.0 TWh);
#   waste   min 0.35, mean 1.04, max 1.35 (9.1 TWh).
# The model runs 9 GW of biomass flat out (cost ~20 EUR/MWh) and keeps waste
# (3.1 GW at 125 EUR/MWh) mostly off. Biomass plants run on fixed feed-in
# tariffs and incinerators burn waste around the clock, so both are bounded
# by the range of 2024: biomass between its minimum and maximum, waste fixed
# at its mean.
BIOMASS_GW = {"min": 3.29, "max": 5.18}
WASTE_GW = 1.04


def set_biomass_and_waste(n: pypsa.Network) -> None:
    g = n.generators
    de = g.bus.str.startswith("DE")
    bio = de & (g.carrier == "biomass")
    cap = g.p_nom[bio].sum() / 1e3
    g.loc[bio, "p_min_pu"] = BIOMASS_GW["min"] / cap
    g.loc[bio, "p_max_pu"] = BIOMASS_GW["max"] / cap
    waste = de & (g.carrier == "waste")
    share = WASTE_GW / (g.p_nom[waste].sum() / 1e3)
    g.loc[waste, ["p_min_pu", "p_max_pu"]] = share


# --- Solar ------------------------------------------------------------------
# Share of German PV capacity in plants below 100 kW (mostly rooftop). These
# are neither controllable by grid operators (Redispatch 2.0 starts at
# 100 kW) nor marketed directly (fixed feed-in tariff, no price response).
# Approximate value from Marktstammdatenregister statistics; check it.
SMALL_SOLAR_SHARE = 0.45
# Curtailing them is a last resort: cost at the day-ahead price floor.
SMALL_SOLAR_CURTAILMENT_COST = 500.0


def split_small_solar(n: pypsa.Network, share: float = SMALL_SOLAR_SHARE) -> None:
    """Split German solar into a controllable part and small plants that are not."""
    g = n.generators
    gens = g.index[
        g.bus.str.startswith("DE") & g.carrier.isin(["solar", "solar-hsat"]) & (g.p_nom > 0)
    ].intersection(n.generators_t.p_max_pu.columns)
    small = pd.Index([f"{x} small" for x in gens])
    pmax = n.generators_t.p_max_pu[gens].set_axis(small, axis=1)
    n.add(
        "Generator",
        small,
        bus=g.loc[gens, "bus"].values,
        carrier=g.loc[gens, "carrier"].values,  # same carrier: still scored
        p_nom=(g.loc[gens, "p_nom"] * share).values,
        efficiency=g.loc[gens, "efficiency"].values,
        marginal_cost=-SMALL_SOLAR_CURTAILMENT_COST,
        p_max_pu=pmax,
    )
    n.generators.loc[gens, "p_nom"] *= 1 - share


# --- French nuclear by month -------------------------------------------------
# The model has one availability for the whole year (71.5 %, 47 GW). EDF
# schedules refuelling and maintenance in summer, so the available fleet is
# high in winter and low in summer. Monthly 95th percentile of hourly French
# nuclear output in 2025 (Energy-Charts public_power), GW, stands for the
# available capacity (the fleet runs below it only in low-price hours).
# September (test week) was not downloaded: mean of August and October.
FR_NUCLEAR_GW = [55.9, 49.8, 47.0, 42.8, 40.1, 40.9, 43.3, 42.8, 44.7, 46.6, 51.9, 55.4]


def set_french_nuclear(n: pypsa.Network) -> None:
    g = n.generators
    idx = g.index[g.bus.str.startswith("FR") & (g.carrier == "nuclear")]
    share = np.array(FR_NUCLEAR_GW)[n.snapshots.month - 1] * 1e3 / g.p_nom[idx].sum()
    pmp = pd.DataFrame(np.tile(share[:, None], len(idx)), index=n.snapshots, columns=idx)
    n.generators_t.p_max_pu = pd.concat(
        [n.generators_t.p_max_pu.drop(columns=idx, errors="ignore"), pmp], axis=1
    )
    g.loc[idx, "p_max_pu"] = 1.0



# --- Must-run and bids below zero -------------------------------------------
# Must-run of German thermal fleets per month, GW. Two derivations from 2024
# (Energy-Charts public_power) were made in parallel; MUST_RUN_VARIANT picks one:
# "low_price": median output in the hours with a German price <= 40 EUR/MWh,
#     when lignite, coal and gas do not earn their costs (what still runs is
#     held on for heat, system services, industry, avoided shutdowns);
#     heat-led gas above that floor is a separate CHP part (set_gas_chp).
# "p10_gas": lowest hour of each month for lignite and coal, monthly 10th
#     percentile of all hours for gas (heat-led CHP as a hard floor).
# "p10_all": monthly 10th percentile of all hours for all three; the monthly
#     minimum is set by a few holiday hours (gas, Jan 2024: min 2.3 GW, p10
#     4.8 GW, mean 8.1 GW). In the cheapest fifth of the training hours
#     p10_gas ran 1.2 (Jan) and 1.3 GW (Jun) less thermal than measured.
MUST_RUN_TABLES = {
    "low_price": {
        "lignite": [3.43, 3.54, 3.46, 3.32, 3.52, 3.37, 3.93, 3.48, 4.40, 5.01, 3.57, 3.64],
        "coal": [1.75, 2.52, 1.51, 1.24, 0.59, 0.68, 0.44, 0.75, 1.50, 1.69, 1.87, 2.08],
        "CCGT": [3.19, 3.79, 3.05, 2.38, 1.78, 1.44, 1.35, 1.37, 1.69, 2.33, 3.35, 3.54],
    },
    "p10_gas": {
        "lignite": [3.31, 3.38, 3.02, 2.53, 2.77, 2.63, 3.03, 2.95, 2.94, 3.95, 3.23, 2.83],
        "coal": [1.49, 1.37, 0.93, 0.61, 0.24, 0.33, 0.24, 0.27, 0.68, 0.62, 1.28, 1.05],
        "CCGT": [4.77, 3.96, 3.06, 2.30, 1.69, 1.36, 1.24, 1.36, 1.61, 2.08, 4.35, 4.00],
    },
    "p10_all": {
        "lignite": [3.64, 3.69, 3.49, 3.10, 3.42, 3.29, 3.63, 3.43, 4.01, 5.17, 6.62, 3.94],
        "coal": [1.93, 1.94, 1.41, 0.97, 0.46, 0.59, 0.35, 0.50, 1.08, 1.12, 2.21, 1.89],
        "CCGT": [4.77, 3.96, 3.06, 2.30, 1.69, 1.36, 1.24, 1.36, 1.61, 2.08, 4.35, 4.00],
    },
}
MUST_RUN_VARIANT = "p10_all"
USE_GAS_CHP = False      # heat-led CHP part above the floor; tested: Jan 14.2, Jun 14.5 with p10_gas (+0.2, not worth it)
USE_COAL_CAPS = True     # available hard coal / lignite capped (set_thermal_availability)
MUST_RUN_MONTHLY_GW = MUST_RUN_TABLES[MUST_RUN_VARIANT]

# Available capacity of German coal fleets in the market, GW.
# Hard coal: units in operation in 2025 from the BNetzA Kraftwerksliste
# (Datenstand 05.11.2026, Land Deutschland): 7.58 GW "InBetrieb" plus 0.2 GW
# retired in 2025/26 outside the reserve (GKH 1, small CHP). The installed
# 15.3 GW of the model also hold 7.4 GW in the grid reserve (Netzreserve
# § 13b EnWG and KVBG: Bexbach, Bergkamen A, Heilbronn 5-7, GKM 7/8,
# Staudinger 5, Zolling, RDK 7, Scholven B/C, ...), which do not bid in the
# day-ahead market. Outages are not deducted. (Before: 10.0 GW, the highest
# hourly output of 2024, reached in January 2024 before further blocks went
# into the reserve; in the Dunkelflaute of Nov/Dec 2024 hard coal stayed
# below 7.4 GW.)
# Lignite: highest hourly output after April 2024, when blocks moved to the
# reserve (Nov 2024); below the 14.7 GW in operation in 2025 by the
# Kraftwerksliste, the difference stands for outages.
AVAILABLE_GW = {"lignite": 13.7, "coal": 7.8}


def set_thermal_availability(n: pypsa.Network) -> None:
    g = n.generators
    de = g.bus.str.startswith("DE")
    for carrier, gw in AVAILABLE_GW.items():
        idx = g.index[de & (g.carrier == carrier)]
        g.loc[idx, "p_max_pu"] = min(1.0, gw * 1e3 / g.p_nom[idx].sum())


# Heat-led gas CHP above the must-run: plants that sell heat run before coal
# in winter. Size per month = median German gas output of 2024 minus the
# must-run floor (Jan 4.3, Jun 0.8, Sep 1.0 GW). Offered at the CCGT cost
# minus a heat credit: the CHP replaces HEAT_PER_EL MWh of heat per MWh of
# power that a gas boiler (BOILER_EFF) would otherwise make.
GAS_MEDIAN_2024_GW = [7.45, 5.68, 5.40, 3.79, 3.11, 2.22, 1.94, 2.27, 2.66, 3.58, 8.27, 7.11]
HEAT_PER_EL = 1.1
BOILER_EFF = 0.9


def set_gas_chp(n: pypsa.Network) -> None:
    """Split the heat-led CHP part off German gas plants (call after
    set_fuel_prices and set_must_run)."""
    g = n.generators
    month = n.snapshots.month - 1
    idx = g.index[g.bus.str.startswith("DE") & (g.carrier == "CCGT") & (g.p_nom > 0)]
    share = g.p_nom[idx] / g.p_nom[idx].sum()
    floor = np.array(MUST_RUN_MONTHLY_GW["CCGT"])[month]
    chp_gw = np.clip(np.array(GAS_MEDIAN_2024_GW)[month] - floor, 0, None)
    if chp_gw.max() <= 0:
        return
    gas = np.array(monthly_fuel_prices()["gas"])[month]
    credit = HEAT_PER_EL * gas / BOILER_EFF
    names = idx + " chp"
    cap = chp_gw.max() * 1e3 * share
    n.add("Generator", names, bus=g.bus[idx].values, carrier="CCGT", p_nom=cap.values,
          efficiency=g.efficiency[idx].values, marginal_cost=0.0)
    t = n.generators_t
    t.p_max_pu = pd.concat([t.p_max_pu, pd.DataFrame(np.outer(chp_gw / chp_gw.max(), np.ones(len(idx))),
                                                     index=n.snapshots, columns=names)], axis=1)
    t.marginal_cost = pd.concat([t.marginal_cost, pd.DataFrame(t.marginal_cost[idx].values - credit[:, None],
                                                               index=n.snapshots, columns=names)], axis=1)
    g = n.generators  # n.add replaced the table
    old = g.p_nom[idx].copy()
    g.loc[idx, "p_nom"] = old - cap.values
    t.p_min_pu[idx] = t.p_min_pu[idx] * (old / g.p_nom[idx]).values  # same floor in GW



# Wind and solar under the market premium offer just below zero (median
# negative price of 2024: -2 EUR/MWh), in all countries of the model.
RES_CARRIERS = ["onwind", "offwind-ac", "offwind-dc", "offwind-float", "solar", "solar-hsat"]
RES_BID = -2.0
# Small German PV on fixed tariffs keeps its own bid (split_small_solar).


def set_must_run(n: pypsa.Network) -> None:
    """Minimum output of German lignite, hard coal and gas, per snapshot by month."""
    g = n.generators
    de = g.bus.str.startswith("DE")
    month = n.snapshots.month - 1
    for carrier, gws in MUST_RUN_MONTHLY_GW.items():
        idx = g.index[de & (g.carrier == carrier)]
        share = np.array(gws)[month] * 1e3 / g.p_nom[idx].sum()
        n.generators_t.p_min_pu = pd.concat(
            [n.generators_t.p_min_pu.drop(columns=idx, errors="ignore").reindex(n.snapshots),
             pd.DataFrame(np.tile(share[:, None], len(idx)), index=n.snapshots, columns=idx)],
            axis=1,
        )


def set_res_bids(n: pypsa.Network) -> None:
    """Wind and solar in direct marketing bid RES_BID; the small German PV
    split off by split_small_solar keeps its own (price-independent) bid."""
    g = n.generators
    res = g.carrier.isin(RES_CARRIERS) & ~g.index.str.endswith(" small")
    g.loc[res, "marginal_cost"] = RES_BID


# --- German pumped storage ---------------------------------------------------
# The model gives the German pumped storage plants 138 GWh (18.7 h at
# 7.4 GW). Plants in Germany hold about 37-40 GWh and are designed for 4-8 h
# (de.wikipedia "Pumpspeicherkraftwerk", 2020; Goldisthal 8.5, Schluchsee 6.1,
# Markersbach 4.0 GWh). BDEW counts ~140 GWh, probably including plants abroad
# feeding the German grid (Vianden, Vorarlberg), which are LU/AT in the model.
# With 138 GWh the model shifts windy Monday energy to Thursday and the
# German price on windy days stays at ~0.75 x the later price.
DE_PHS_GWH = 40.0


def set_german_phs_volume(n: pypsa.Network) -> None:
    su = n.storage_units
    idx = su.index[su.bus.str.startswith("DE") & (su.carrier == "PHS")]
    su.loc[idx, "max_hours"] = DE_PHS_GWH * 1e3 / su.p_nom[idx].sum()


# --- Line limits ------------------------------------------------------------
# Share of the thermal rating usable for lines inside Germany (N-1 margin).
# PyPSA-Eur default 0.7. Curtailment depends strongly on it.
DE_LINE_LIMIT = 0.7


def set_line_limit(n: pypsa.Network) -> None:
    de = n.lines.bus0.str.startswith("DE") & n.lines.bus1.str.startswith("DE")
    n.lines.loc[de, "s_max_pu"] = DE_LINE_LIMIT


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
    if SCALE_RES_TO_WEEK:
        scale_res_to_week(n)
    move_offshore_to_real_seas(n)
    correct_wind_profiles(n)
    split_gas_by_efficiency(n)
    set_fuel_prices(n)
    set_biomass_and_waste(n)
    set_must_run(n)
    if USE_GAS_CHP:
        set_gas_chp(n)
    if USE_COAL_CAPS:
        set_thermal_availability(n)
    set_french_nuclear(n)
    set_res_bids(n)
    split_small_solar(n)
    set_line_limit(n)
    set_german_phs_volume(n)

    # Examples (remove the comment sign to try one):
    #
    # Gas price of 2025 instead of the model's default assumption:
    # gas = n.generators.carrier.isin(["CCGT", "OCGT"])
    # n.generators.loc[gas, "marginal_cost"] += (36.0 - 42.9) / n.generators.efficiency[gas]
    #
    # Let lines be loaded to 100 % instead of 70 %:
    # n.lines.s_max_pu = 1.0
