# SPDX-FileCopyrightText: Contributors to PyPSA-Eur <https://github.com/pypsa/pypsa-eur>
#
# SPDX-License-Identifier: MIT
"""
Grid-caused curtailment of wind and solar in Germany, broken down.

Run:  pixi run python workshop/plot_curtailment.py

Same definition as scripts/backcast/compute_metrics.py: available minus used
power of German wind and solar, grid run minus market run, per hour and not
below zero. Broken down here by day, technology and node for the two
training weeks (with the observed TSO curtailment) and the test week (model
only). Writes to workshop/figures/curtailment/:

- curtailment_daily.png          daily GWh, model against observed
- curtailment_by_technology.png  hourly GW by onshore wind, offshore wind, solar
- curtailment_map.png            weekly GWh per node
- curtailment_runs.png           curtailment in the grid and in the market run
- curtailment_summary.csv        the numbers behind the figures
"""

import sys
from pathlib import Path

import geopandas as gpd
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pypsa

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "workshop/plotstyle"))
import studystyle as st  # noqa: E402

WEEKS = {"2025-01-06": "Training, January", "2025-06-23": "Training, June", "2025-09-15": "Test, September"}
TECH = {
    "Onshore wind": ["onwind"],
    "Offshore wind": ["offwind-ac", "offwind-dc", "offwind-float"],
    "Solar": ["solar", "solar-hsat"],
}
OUT = ROOT / "workshop/figures/curtailment"
OUT.mkdir(parents=True, exist_ok=True)
WDIR = ROOT / "results/de-backcast-2025/backcast/weeks"
TZ = "Europe/Berlin"

st.use()


def curtailed(n):
    """MW curtailed per German wind/solar generator and hour (available - used, >= 0)."""
    g = n.generators
    carriers = sum(TECH.values(), [])
    gens = g.index[g.carrier.isin(carriers) & (g.bus.map(n.buses.country) == "DE")]
    avail = n.get_switchable_as_dense("Generator", "p_max_pu")[gens] * g.p_nom[gens]
    return (avail - n.generators_t.p[gens]).clip(lower=0), g.carrier[gens], g.bus[gens]


def to_local(idx):
    return pd.DatetimeIndex(idx).tz_localize("UTC").tz_convert(TZ).tz_localize(None)


rows, data = [], {}
for week, title in WEEKS.items():
    pred = pd.read_csv(WDIR / week / "predictions.csv", index_col=0, parse_dates=True)
    sns = pred.index
    cg, car, bus = curtailed(pypsa.Network(WDIR / week / "solved_grid.nc"))
    cm, car_m, bus_m = curtailed(pypsa.Network(WDIR / week / "solved_market.nc"))
    cg, cm = cg.loc[sns], cm.loc[sns].reindex(columns=cg.columns, fill_value=0)
    tech_of = {c: t for t, cs in TECH.items() for c in cs}
    grp = car.map(tech_of)
    by_tech = pd.DataFrame({t: (cg.T.groupby(grp).sum().T[t] - cm.T.groupby(grp).sum().T[t]).clip(lower=0)
                            for t in TECH})
    total = pred.curtailment_model  # the scored series
    node = bus.str.split(" ").str[:2].str.join(" ")
    by_node = (cg.T.groupby(node).sum().T - cm.T.groupby(node).sum().T.reindex(columns=cg.T.groupby(node).sum().T.columns, fill_value=0)).clip(lower=0).sum() / 1e3
    day = to_local(sns).normalize()
    daily = pd.DataFrame({"model": total.groupby(day).sum().values / 1e3}, index=day.unique())
    if "curtailment_observed" in pred:
        daily["observed"] = pred.curtailment_observed.groupby(day).sum().values / 1e3
    data[week] = dict(title=title, pred=pred, by_tech=by_tech, by_node=by_node, daily=daily,
                      grid=cg.sum(axis=1), market=cm.sum(axis=1), total=total)
    row = {"week": week, "model_gwh": total.sum() / 1e3,
           "observed_gwh": pred.curtailment_observed.sum() / 1e3 if "curtailment_observed" in pred else np.nan,
           "grid_run_gwh": cg.sum().sum() / 1e3, "market_run_gwh": cm.sum().sum() / 1e3,
           "peak_model_gw": total.max() / 1e3}
    row.update({f"{t.lower().replace(' ', '_')}_gwh": by_tech[t].sum() / 1e3 for t in TECH})
    row.update({"top_nodes": "; ".join(f"{k} {v:.0f}" for k, v in by_node.nlargest(5).items())})
    rows.append(row)

summary = pd.DataFrame(rows).set_index("week")
summary.round(1).to_csv(OUT / "curtailment_summary.csv")
print(summary.round(1).T.to_string())

# --- 1. daily -------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(10, 3.4), sharey=True)
for ax, (week, d) in zip(axes, data.items()):
    dd = d["daily"]
    x = np.arange(len(dd))
    if "observed" in dd:
        st.bars(ax, x - 0.2, dd.observed.values, color=st.TEXT, width=0.38)
        st.bars(ax, x + 0.2, dd.model.values, color=st.BLUE, width=0.38)
        mae = (dd.model - dd.observed).abs().mean()
        sub = f"model {dd.model.sum():.0f} / observed {dd.observed.sum():.0f} GWh, MAE {mae:.1f}"
    else:
        st.bars(ax, x, dd.model.values, color=st.BLUE, width=0.55)
        sub = f"model {dd.model.sum():.0f} GWh, no observed data"
    ax.set_xticks(x, [t.strftime("%a\n%d") for t in dd.index])
    ax.set_title(f"{d['title']}: grid-caused\ncurtailment per day, GWh\n{sub}", loc="left", fontsize=9)
st.legend_squares(axes[0], [(st.TEXT, "Observed (TSO redispatch)"), (st.BLUE, "Model")], loc="upper right")
fig.savefig(OUT / "curtailment_daily.png", dpi=300)
plt.close(fig)

# --- 2. by technology -----------------------------------------------------------------
cols = {t: st.GROUPS[t] for t in TECH}
fig, axes = plt.subplots(3, 1, figsize=(8.6, 8.2))
for ax, (week, d) in zip(axes, data.items()):
    bt = d["by_tech"] / 1e3
    x = to_local(bt.index)
    ax.stackplot(x, bt.T.values, colors=list(cols.values()), linewidth=0)
    if "curtailment_observed" in d["pred"]:
        ax.step(x, d["pred"].curtailment_observed / 1e3, where="post", color=st.TEXT, lw=1.1)
    shares = (bt.sum() / bt.sum().sum() * 100).round(0)
    ax.set_title(f"{d['title']}: grid-caused curtailment in Germany by technology, GW   "
                 f"(onshore {shares['Onshore wind']:.0f} %, offshore {shares['Offshore wind']:.0f} %, "
                 f"solar {shares['Solar']:.0f} %)", loc="left", fontsize=9)
    ax.xaxis.set_major_locator(mdates.DayLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%a %d %b"))
    ax.margins(x=0)
items = [(c, t) for t, c in cols.items()]
st.legend_squares(axes[0], items + [(st.TEXT, "Observed total")], loc="upper right", ncol=4)
fig.savefig(OUT / "curtailment_by_technology.png", dpi=300)
plt.close(fig)

# --- 3. map ------------------------------------------------------------------------------
regions = gpd.read_file(ROOT / "resources/de-backcast-2025/onshore_regions.geojson").set_index("name")
de = regions[regions.index.str.startswith("DE")]
pts = de.to_crs(3035).representative_point()
fig, axes = plt.subplots(1, 3, figsize=(10, 4.6))
vmax = max(d["by_node"].max() for d in data.values())
for ax, (week, d) in zip(axes, data.items()):
    de.to_crs(3035).plot(ax=ax, color=st.LAND, edgecolor="white", linewidth=0.4)
    bn = d["by_node"].reindex(de.index).fillna(0)
    keep = bn > 0.5
    ax.scatter(pts[keep].x, pts[keep].y, s=bn[keep] / vmax * 600, color=st.BLUE, alpha=0.75, lw=0)
    for name in bn.nlargest(3).index[bn.nlargest(3) > 0.15 * vmax]:
        ax.annotate(f"{bn[name]:.0f}", (pts[name].x, pts[name].y), xytext=(0, 0), textcoords="offset points",
                    ha="center", va="center", fontsize=7, color="white", fontweight="bold")
    st.map_axes(ax)
    ax.set_title(f"{d['title']}\ncurtailment per node, GWh (week)", loc="left", fontsize=9)
fig.text(0.01, 0.01, "Circle area proportional to the week's grid-caused curtailment at the node "
         "(grid run minus market run); the largest circles are labelled.", fontsize=7.5, color=st.FAINT)
fig.savefig(OUT / "curtailment_map.png", dpi=300)
plt.close(fig)

# --- 4. grid vs market run ---------------------------------------------------------------
fig, axes = plt.subplots(3, 1, figsize=(8.6, 7.4))
for ax, (week, d) in zip(axes, data.items()):
    x = to_local(d["grid"].index)
    ax.plot(x, d["grid"] / 1e3, color=st.BLUE, lw=1.2)
    ax.plot(x, d["market"] / 1e3, color=st.NEUTRAL, lw=1.2)
    ax.fill_between(x, d["market"] / 1e3, d["grid"] / 1e3, where=d["grid"] > d["market"], color=st.BLUE,
                    alpha=0.15, lw=0)
    ax.set_title(f"{d['title']}: wind and solar not used in Germany, GW   (grid run "
                 f"{d['grid'].sum() / 1e3:.0f}, market run {d['market'].sum() / 1e3:.0f} GWh)", loc="left",
                 fontsize=9)
    ax.xaxis.set_major_locator(mdates.DayLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%a %d %b"))
    ax.margins(x=0)
st.legend_squares(axes[0], [(st.BLUE, "Grid run (all line limits)"), (st.NEUTRAL, "Market run (one price zone)"),
                            (st.BLUE, "Difference = grid-caused curtailment", 0.15)], loc="upper right")
fig.savefig(OUT / "curtailment_runs.png", dpi=300)
plt.close(fig)
print(OUT)
