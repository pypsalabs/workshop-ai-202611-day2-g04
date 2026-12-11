# SPDX-FileCopyrightText: Contributors to PyPSA-Eur <https://github.com/pypsa/pypsa-eur>
#
# SPDX-License-Identifier: MIT
"""
Plot every input profile the calibration changes, before against after.

Run:  pixi run python workshop/plot_profiles.py

Writes PNGs (300 dpi) to workshop/figures/profiles/:

- wind_correction.png      capacity-factor mapping and duration curves (2025 without September)
- offshore_by_sea.png      German offshore capacity, North Sea and Baltic
- res_availability.png     available wind and solar in Germany, all three weeks
- fuel_co2_prices.png      monthly fuel and CO2 prices against the flat cost data
- fleet_by_month.png       French nuclear, German must-run, biomass and waste
- trade_limits.png         JAO limits of DE-LU per week (net position and MaxBex)

"Before" is the network the workflow builds (grey), "after" the same network
after ``calibrate()`` (in the colour of the technology). Inputs only: no solve.
"""

import copy
import sys
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pypsa

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "workshop"))
sys.path.insert(0, str(ROOT / "workshop/plotstyle"))

import calibration as cal  # noqa: E402
import studystyle as st  # noqa: E402
from scripts.backcast.common import week_window  # noqa: E402
from scripts.backcast.solve_week import cut_week, prepare_dispatch  # noqa: E402

OUT = ROOT / "workshop/figures/profiles"
OUT.mkdir(parents=True, exist_ok=True)
WEEKS = {"2025-01-06": "Training, January", "2025-06-23": "Training, June", "2025-09-15": "Test, September"}
MONTHS = ["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"]
ON, OFF, PV = st.GROUPS["Onshore wind"], st.GROUPS["Offshore wind"], st.GROUPS["Solar"]

st.use()
year = pypsa.Network(ROOT / "resources/de-backcast-2025/networks/backcast_2025.nc")


def de(n, carriers):
    g = n.generators
    return g.index[g.bus.str.startswith("DE") & g.carrier.isin(carriers) & (g.p_nom > 0)]


def available(n, carriers):
    """Available power in GW, sum over German generators of these carriers."""
    idx = de(n, carriers)
    pmax = n.get_switchable_as_dense("Generator", "p_max_pu")[idx]
    return (pmax * n.generators.p_nom[idx]).sum(axis=1) / 1e3


def fleet_cf(n, carriers, keep):
    idx = de(n, carriers)
    pmp = n.generators_t.p_max_pu.loc[keep, idx]
    return (pmp * n.generators.p_nom[idx]).sum(axis=1) / n.generators.p_nom[idx].sum()


def save(fig, name):
    fig.savefig(OUT / name, dpi=300)
    plt.close(fig)
    print(OUT / name)


OFFSHORE = ["offwind-ac", "offwind-dc", "offwind-float"]
SOLAR = ["solar", "solar-hsat"]

# --- 1. wind correction --------------------------------------------------------
after_year = copy.deepcopy(year)
cal.move_offshore_to_real_seas(after_year)
before_moved = copy.deepcopy(after_year)  # offshore moved, profiles not yet mapped
cal.correct_wind_profiles(after_year)
keep = year.snapshots.month != 9

fig, axes = plt.subplots(2, 2, figsize=(7.6, 5.8))
x = np.linspace(0, 1, 101)
ax = axes[0, 0]
ax.plot(x, x, color=st.NEUTRAL, lw=1.2)
ax.plot(x, cal.ONSHORE_A * (1 - np.exp(-x / cal.ONSHORE_TAU)), color=ON, lw=1.6)
ax.set_title("Onshore wind: model capacity factor\nmapped to fleet output", loc="left")
ax.set_xlabel("Capacity factor from the weather data")
ax.annotate("unchanged", (0.85, 0.85), xytext=(-4, 6), textcoords="offset points", ha="right", fontsize=7.5)
ax.annotate("calibrated", (0.85, cal.ONSHORE_A * (1 - np.exp(-0.85 / cal.ONSHORE_TAU))),
            xytext=(0, -12), textcoords="offset points", ha="center", fontsize=7.5)
ax = axes[0, 1]
ax.plot(x, x, color=st.NEUTRAL, lw=1.2)
ax.plot(x, np.clip(cal.OFFSHORE_C * x ** cal.OFFSHORE_B, 0, 1), color=OFF, lw=1.6)
ax.set_title("Offshore wind: model capacity factor\nmapped to fleet output", loc="left")
ax.set_xlabel("Capacity factor from the weather data")
for ax, carriers, col, name in [(axes[1, 0], ["onwind"], ON, "Onshore"), (axes[1, 1], OFFSHORE, OFF, "Offshore")]:
    b = np.sort(fleet_cf(year, carriers, keep).values)[::-1]
    a = np.sort(fleet_cf(after_year, carriers, keep).values)[::-1]
    h = np.arange(len(b)) / len(b) * 100
    ax.plot(h, b, color=st.NEUTRAL, lw=1.4)
    ax.plot(h, a, color=col, lw=1.6)
    ax.set_title(f"{name} wind in Germany, 2025 without September:\nhours sorted by capacity factor", loc="left")
    ax.set_xlabel("Share of hours, %")
    ax.annotate(f"before, mean {b.mean():.2f}", (h[len(h) // 12], b[len(b) // 12]), xytext=(6, 4),
                textcoords="offset points", fontsize=7.5)
    ax.annotate(f"after, mean {a.mean():.2f}", (h[len(h) // 3], a[len(a) // 3]), xytext=(6, -12),
                textcoords="offset points", fontsize=7.5)
for ax in axes.flat:
    ax.set_ylim(0, 1)
save(fig, "wind_correction.png")

# --- 2. offshore by sea --------------------------------------------------------
fig, ax = plt.subplots(figsize=(5.6, 3.2))
seas = {}
for label, n in [("Before", year), ("After", after_year)]:
    idx = de(n, OFFSHORE)
    baltic = n.generators.bus[idx].isin(cal.BALTIC_NODES)
    seas[label] = {"North Sea": n.generators.p_nom[idx][~baltic].sum() / 1e3,
                   "Baltic Sea": n.generators.p_nom[idx][baltic].sum() / 1e3}
xpos = np.arange(2)
st.bars(ax, xpos - 0.2, [seas["Before"][s] for s in ["North Sea", "Baltic Sea"]], color=st.NEUTRAL,
        width=0.38, fmt="{:.1f}")
st.bars(ax, xpos + 0.2, [seas["After"][s] for s in ["North Sea", "Baltic Sea"]], color=OFF, width=0.38,
        fmt="{:.1f}")
ax.set_xticks(xpos, ["North Sea", "Baltic Sea"])
ax.set_title("Offshore wind capacity in Germany by sea, 2025, GW", loc="left")
ax.set_ylim(0, 10.5)
st.legend_squares(ax, [(st.NEUTRAL, "Before (spread by near-shore potential)"), (OFF, "After (real fleet)")],
                  loc="upper right")
save(fig, "offshore_by_sea.png")

# --- 3. wind and solar availability per week -------------------------------------
fig, axes = plt.subplots(3, 3, figsize=(10, 7.2), sharey="row")
for j, (week, title) in enumerate(WEEKS.items()):
    _, start, end = week_window(week, 2, "Europe/Berlin")
    nb = copy.deepcopy(year)
    cut_week(nb, week, 2, "Europe/Berlin")
    prepare_dispatch(nb, 4000)
    na = copy.deepcopy(nb)
    cal.calibrate(na, "grid", {})
    sl = slice(start, end - pd.Timedelta("1h"))
    t = pd.DatetimeIndex(nb.snapshots[(nb.snapshots >= start) & (nb.snapshots < end)])
    t_local = t.tz_localize("UTC").tz_convert("Europe/Berlin").tz_localize(None)
    for i, (carriers, col, name) in enumerate([(["onwind"], ON, "Onshore wind"), (OFFSHORE, OFF, "Offshore wind"),
                                               (SOLAR, PV, "Solar")]):
        ax = axes[i, j]
        b, a = available(nb, carriers).loc[sl], available(na, carriers).loc[sl]
        ax.plot(t_local, b.values, color=st.NEUTRAL, lw=1.1)
        ax.plot(t_local, a.values, color=col, lw=1.4)
        if i == 0:
            ax.set_title(f"{title}\n{name} available in Germany, GW", loc="left")
        else:
            ax.set_title(f"{name} available, GW" + (" (unchanged)" if name == "Solar" else ""), loc="left")
        ax.xaxis.set_major_locator(mdates.DayLocator(interval=2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
        ax.margins(x=0)
    del nb, na
st.legend_squares(axes[0, 2], [(st.NEUTRAL, "Before"), (ON, "After")], loc="upper right")
save(fig, "res_availability.png")

# --- 4. fuel and CO2 prices ------------------------------------------------------
prices = cal.monthly_fuel_prices()
panels = [
    ("Gas (TTF), EUR/MWh fuel", prices["gas"], cal.MODEL_FUEL_EUR_MWH["gas"], st.GROUPS["Gas"]),
    ("Hard coal, EUR/MWh fuel", prices["coal"], cal.MODEL_FUEL_EUR_MWH["coal"], st.GROUPS["Coal"]),
    ("Oil (Brent), EUR/MWh fuel", prices["oil"], cal.MODEL_FUEL_EUR_MWH["oil"], st.GROUPS["Oil"]),
    ("Lignite, EUR/MWh fuel (short-run)", [cal.LIGNITE_FUEL_EUR_MWH] * 12, cal.MODEL_LIGNITE_FUEL,
     st.GROUPS["Lignite"]),
    ("CO2 (EU ETS auctions), EUR/t", cal.ETS_EUR_T, cal.MODEL_CO2_EUR_T, st.BLUE),
]
fig, axes = plt.subplots(2, 3, figsize=(9.6, 5.4))
m = np.arange(1, 13)
for ax, (title, after, before, col) in zip(axes.flat, panels):
    ax.plot(m, [before] * 12, color=st.NEUTRAL, lw=1.4)
    st.line(ax, m, after, color=col)
    for wm in (1, 6, 9):
        ax.axvspan(wm - 0.4, wm + 0.4, color="#f2f2f2", zorder=0, lw=0)
    ax.set_xticks(m, MONTHS)
    ax.set_title(title, loc="left")
    ax.set_ylim(0, max(max(after), before) * 1.2)
    below = title.startswith("CO2")
    ax.annotate(f"cost data {before:.1f}", (12, before), xytext=(0, -12 if below else 5),
                textcoords="offset points", ha="right", fontsize=7.5)
ax = axes.flat[-1]
ax.axis("off")
ax.text(0, 0.9, "Grey: flat value of the cost data the\nnetwork was built with.\n\n"
        "Colour: 2025 monthly values used by\ncalibrate() (World Bank, ECB, EU ETS).\n\n"
        "Shaded: months of the three weeks\n(January, June, September).", va="top", fontsize=8,
        color=st.TEXT)
save(fig, "fuel_co2_prices.png")

# --- 5. fleet by month -------------------------------------------------------------
g = year.generators
fr = g.index[g.bus.str.startswith("FR") & (g.carrier == "nuclear")]
fr_before = (g.p_nom[fr] * g.p_max_pu[fr]).sum() / 1e3
if fr.intersection(year.generators_t.p_max_pu.columns).size:
    fr_before = (year.generators_t.p_max_pu[fr].mean() * g.p_nom[fr]).sum() / 1e3

fig, axes = plt.subplots(2, 3, figsize=(9.6, 5.4))
ax = axes[0, 0]
ax.plot(m, [fr_before] * 12, color=st.NEUTRAL, lw=1.4)
st.line(ax, m, cal.FR_NUCLEAR_GW, color=st.GROUPS["Nuclear"])
ax.set_title("French nuclear available, GW", loc="left")
ax.set_ylim(0, 60)
for ax, (carrier, name, group) in zip(axes.flat[1:4], [("lignite", "Lignite", "Lignite"),
                                                       ("coal", "Hard coal", "Coal"),
                                                       ("CCGT", "Gas (CHP)", "Gas")]):
    col = st.GROUPS[group]
    ax.plot(m, [0] * 12, color=st.NEUTRAL, lw=1.4)
    st.line(ax, m, cal.MUST_RUN_MONTHLY_GW[carrier], color=col)
    top = max(cal.MUST_RUN_MONTHLY_GW[carrier]) * 1.35
    if carrier in cal.AVAILABLE_GW:
        inst = g.p_nom[g.bus.str.startswith("DE") & (g.carrier == carrier)].sum() / 1e3
        avail = cal.AVAILABLE_GW[carrier]
        ax.plot(m, [inst] * 12, color=st.NEUTRAL, lw=1.4)
        ax.plot(m, [avail] * 12, color=col, lw=1.4)
        ax.annotate(f"before: {inst:.1f} installed", (12, inst), xytext=(0, 4), textcoords="offset points",
                    ha="right", fontsize=7.5, color=st.TEXT)
        ax.annotate(f"after: {avail:.1f} available", (12, avail), xytext=(0, -11), textcoords="offset points",
                    ha="right", fontsize=7.5, color=st.TEXT)
        ax.annotate("must-run (before: none)", (1, max(cal.MUST_RUN_MONTHLY_GW[carrier])), xytext=(0, 6),
                    textcoords="offset points", fontsize=7.5, color=st.TEXT)
        ax.set_title(f"{name} in Germany, GW", loc="left")
        top = inst * 1.15
    else:
        ax.set_title(f"Must-run, {name}, GW", loc="left")
        ax.annotate("before: no must-run", (1, 0), xytext=(0, 5), textcoords="offset points", fontsize=7.5,
                    color=st.FAINT)
    ax.set_ylim(0, top)
for ax in axes.flat[:4]:
    for wm in (1, 6, 9):
        ax.axvspan(wm - 0.4, wm + 0.4, color="#f2f2f2", zorder=0, lw=0)
    ax.set_xticks(m, MONTHS)
ax = axes[1, 1]
bio_cap = g.p_nom[g.bus.str.startswith("DE") & (g.carrier == "biomass")].sum() / 1e3
waste_cap = g.p_nom[g.bus.str.startswith("DE") & (g.carrier == "waste")].sum() / 1e3
pos = np.arange(2)
ax.bar(pos - 0.2, [bio_cap, waste_cap], width=0.38, color=st.NEUTRAL, lw=0)
ax.bar(pos + 0.2, [cal.BIOMASS_GW["max"] - cal.BIOMASS_GW["min"], 0.08], width=0.38,
       bottom=[cal.BIOMASS_GW["min"], cal.WASTE_GW - 0.04], color=st.GROUPS["Biomass"], lw=0)
ax.set_xticks(pos, ["Biomass", "Waste"])
ax.set_title("Biomass and waste in Germany, GW", loc="left")
ax.annotate(f"before: {bio_cap:.1f} GW, cost 20,\nruns flat out", (-0.39, bio_cap), xytext=(0, 4),
            textcoords="offset points", ha="left", fontsize=7)
ax.annotate(f"after: {cal.BIOMASS_GW['min']}-{cal.BIOMASS_GW['max']}", (0.2, cal.BIOMASS_GW["max"]),
            xytext=(0, 4), textcoords="offset points", ha="center", fontsize=7)
ax.annotate(f"before: {waste_cap:.1f} GW\nat 125 EUR/MWh", (0.8, waste_cap), xytext=(0, 4),
            textcoords="offset points", ha="center", fontsize=7)
ax.annotate(f"after: fixed {cal.WASTE_GW}", (1.2, cal.WASTE_GW), xytext=(0, 6), textcoords="offset points",
            ha="center", fontsize=7)
ax.set_ylim(0, bio_cap * 1.45)
ax = axes[1, 2]
ax.axis("off")
ax.text(0, 0.9, "Grey: as the workflow builds it.\n\nColour: after calibrate().\nNuclear: monthly 95th "
        "percentile of\nFrench output 2025. Must-run: 10th\npercentile of hourly output of each\nmonth 2024.\n"
        "Available: lignite highest hourly\noutput of 2024, hard coal 2025\nmarket units (BNetzA list).\n"
        "Biomass, waste: range of 2024\n(all Energy-Charts).", va="top", fontsize=8, color=st.TEXT)
save(fig, "fleet_by_month.png")

# --- 6. trade limits ------------------------------------------------------------------
jao = ROOT / "data/backcast/jao"
fig, axes = plt.subplots(2, 3, figsize=(10, 5.6), sharey="row")
nb_cols = ["AT", "BE", "CZ", "FR", "NL", "PL"]
nb_colors = dict(zip(nb_cols, [st.VERMILLION, st.ORANGE, st.GREEN, st.BLUE, st.SKY, st.PINK]))
for j, (week, title) in enumerate(WEEKS.items()):
    _, start, end = week_window(week, 2, "Europe/Berlin")
    npos = pd.read_csv(jao / f"maxNetPos_{week}.csv", index_col=0, parse_dates=True).loc[start:end]
    bex = pd.read_csv(jao / f"maxBex_{week}.csv", index_col=0, parse_dates=True).loc[start:end]
    t_local = npos.index.tz_localize("UTC").tz_convert("Europe/Berlin").tz_localize(None)
    ax = axes[0, j]
    ax.plot(t_local, npos.maxDE / 1e3, color=st.TEXT, lw=1.2)
    ax.plot(t_local, npos.minDE / 1e3, color=st.FAINT, lw=1.2)
    ax.axhline(0, color=st.TEXT, lw=0.6)
    ax.set_title(f"{title}\nDE-LU net position limits in Core, GW", loc="left")
    ax.set_ylim(-27, 27)
    ax.text(t_local[0], 23, "max export (positive)", fontsize=7.5, color=st.TEXT)
    ax.text(t_local[0], -26, "max import (negative)", fontsize=7.5, color=st.TEXT)
    ax = axes[1, j]
    t_b = bex.index.tz_localize("UTC").tz_convert("Europe/Berlin").tz_localize(None)
    for c in nb_cols:
        ax.plot(t_b, bex[f"DE_{c}"] / 1e3, color=nb_colors[c], lw=1.0)
    ax.set_title("MaxBex, export from DE-LU per border, GW", loc="left")
    for a in axes[:, j]:
        a.xaxis.set_major_locator(mdates.DayLocator(interval=2))
        a.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
        a.margins(x=0)
st.legend_squares(axes[1, 2], [(nb_colors[c], f"to {c}") for c in nb_cols], loc="upper left",
                  bbox_to_anchor=(1.0, 1.0), fontsize=7.5)
save(fig, "trade_limits.png")
