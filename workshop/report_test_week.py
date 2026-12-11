# SPDX-FileCopyrightText: Contributors to PyPSA-Eur <https://github.com/pypsa/pypsa-eur>
#
# SPDX-License-Identifier: MIT
"""
All model results of the test week (15-21 September 2025) in one place.

Run:  pixi run python workshop/report_test_week.py

Model results only: the observed data of the test week stays with the
organisers and is not used. Price and curtailment come from the handed-in
file workshop/submission/2025-09-15.csv; generation, trade and price setters
from the solved networks of the same model (results/.../weeks/2025-09-15/).

Writes to workshop/figures/test_week/:
  price_curtailment.png    hourly price and grid-caused curtailment
  generation_mix.png       German supply per day by technology
  trade.png                exchange per day by neighbour
  price_duration.png       hours sorted by price, test week against the
                           training weeks (model and observed)
  daily_summary.csv, generation_by_technology.csv, trade_by_border.csv,
  price_setters.csv, curtailment_by_technology.csv
  summary.md               the key numbers in text
  comparison.png, diagnosis.png  copies of the workflow and diagnosis plots
"""

import shutil
import sys
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pypsa

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "workshop/plotstyle"))
import studystyle as st  # noqa: E402

WEEK = "2025-09-15"
TZ = "Europe/Berlin"
WDIR = ROOT / f"results/de-backcast-2025/backcast/weeks/{WEEK}"
OUT = ROOT / "workshop/figures/test_week"
OUT.mkdir(parents=True, exist_ok=True)
ZONE = {"DE", "LU"}
VRES = {"Onshore wind": ["onwind"], "Offshore wind": ["offwind-ac", "offwind-dc", "offwind-float"],
        "Solar": ["solar", "solar-hsat"]}

st.use()
sub = pd.read_csv(ROOT / f"workshop/submission/{WEEK}.csv", index_col=0, parse_dates=True)
sns = sub.index
local = sns.tz_localize("UTC").tz_convert(TZ).tz_localize(None)
day = local.normalize()
price, curt = sub.price_eur_mwh, sub.curtailment_mw

market = pypsa.Network(WDIR / "solved_market.nc")
grid = pypsa.Network(WDIR / "solved_grid.nc")
country = market.buses.country
g = market.generators
de_g = g.index[g.bus.map(country) == "DE"]

# --- generation by group (market run) ----------------------------------------------
gen = market.generators_t.p.loc[sns, de_g].T.groupby(g.carrier[de_g]).sum().T
su = market.storage_units
de_su = su.index[su.bus.map(country) == "DE"]
sto = market.storage_units_t.p.loc[sns, de_su].T.groupby(su.carrier[de_su]).sum().T
supply = st.by_group(pd.concat([gen, sto.clip(lower=0)], axis=1).T.groupby(level=0).sum()).T
supply = supply.drop(columns=[c for c in supply if "shed" in c.lower()], errors="ignore")
supply = supply.loc[:, supply.sum() > 1]
loads = market.loads.index[market.loads.bus.map(country) == "DE"]
load = market.loads_t.p.loc[sns, loads].sum(axis=1)

# --- trade per neighbour (market run, + = export from DE-LU) ---------------------------
flows = {}
for comp in ["Line", "Link"]:
    df = market.static(comp)
    p0 = market.dynamic(comp)["p0"].loc[sns]
    c0, c1 = df.bus0.map(country), df.bus1.map(country)
    for nb in sorted(set(c0.dropna()) | set(c1.dropna())):
        if nb in ZONE:
            continue
        out = df.index[c0.isin(ZONE) & (c1 == nb)].intersection(p0.columns)
        inn = df.index[c1.isin(ZONE) & (c0 == nb)].intersection(p0.columns)
        if len(out) or len(inn):
            flows[nb] = flows.get(nb, 0) + p0[out].sum(axis=1) - p0[inn].sum(axis=1)
trade = pd.DataFrame(flows)
net_export = trade.sum(axis=1)

# --- price setters ----------------------------------------------------------------------
mc = market.get_switchable_as_dense("Generator", "marginal_cost").loc[sns, de_g]
p = market.generators_t.p.loc[sns, de_g]
pmax = market.get_switchable_as_dense("Generator", "p_max_pu").loc[sns, de_g] * g.p_nom[de_g]
pmin = market.get_switchable_as_dense("Generator", "p_min_pu").loc[sns, de_g] * g.p_nom[de_g]
setter = pd.Series("abroad or storage", index=sns)
for t in sns:
    m = (p.loc[t] > pmin.loc[t] + 1) & (p.loc[t] < pmax.loc[t] - 1) & ((mc.loc[t] - price[t]).abs() < 1.0)
    cand = de_g[m.values]
    if len(cand):
        setter[t] = st.group(g.carrier[cand].value_counts().index[0])
    elif price[t] <= 0.5:
        setter[t] = "surplus (price at or below 0)"

# --- curtailment by technology (grid minus market run) -----------------------------------
def unused(n):
    gg = n.generators
    idx = gg.index[(gg.bus.map(n.buses.country) == "DE") & gg.carrier.isin(sum(VRES.values(), []))]
    av = n.get_switchable_as_dense("Generator", "p_max_pu").loc[sns, idx] * gg.p_nom[idx]
    return (av - n.generators_t.p.loc[sns, idx]).clip(lower=0), gg.carrier[idx]

ug, cg = unused(grid)
um, cm = unused(market)
tech_of = {c: t for t, cs in VRES.items() for c in cs}
curt_tech = pd.DataFrame({t: (ug.T.groupby(cg.map(tech_of)).sum().T[t]
                              - um.T.groupby(cm.map(tech_of)).sum().T[t]).clip(lower=0) for t in VRES})

# --- tables ---------------------------------------------------------------------------------
vres_avail = {t: (market.get_switchable_as_dense("Generator", "p_max_pu").loc[sns, de_g[g.carrier[de_g].isin(cs)]]
                  * g.p_nom[de_g[g.carrier[de_g].isin(cs)]]).sum(axis=1) for t, cs in VRES.items()}
daily = pd.DataFrame({
    "price_mean": price.groupby(day).mean(), "price_min": price.groupby(day).min(),
    "price_max": price.groupby(day).max(), "negative_hours": (price < 0).groupby(day).sum(),
    "curtailment_gwh": curt.groupby(day).sum() / 1e3,
    "load_gwh": load.groupby(day.values).sum().values / 1e3,
    "wind_available_gwh": (vres_avail["Onshore wind"] + vres_avail["Offshore wind"]).groupby(day.values).sum().values / 1e3,
    "solar_available_gwh": vres_avail["Solar"].groupby(day.values).sum().values / 1e3,
    "net_export_gwh": net_export.groupby(day.values).sum().values / 1e3,
})
daily.index = pd.Index(daily.index.strftime("%a %d %b"), name="day")
daily.round(1).to_csv(OUT / "daily_summary.csv")
(supply.sum() / 1e3).round(0).rename("GWh").to_csv(OUT / "generation_by_technology.csv")
tb = pd.DataFrame({"net_export_gwh": trade.sum() / 1e3, "max_export_gw": trade.max() / 1e3,
                   "max_import_gw": -trade.min() / 1e3})
tb.round(1).to_csv(OUT / "trade_by_border.csv")
setter.value_counts().rename("hours").to_csv(OUT / "price_setters.csv")
(curt_tech.sum() / 1e3).round(1).rename("GWh").to_csv(OUT / "curtailment_by_technology.csv")

# --- figure 1: price and curtailment --------------------------------------------------------
fig, axes = plt.subplots(2, 1, figsize=(8.6, 5.8), sharex=True)
ax = axes[0]
ax.plot(local, price, color=st.BLUE, lw=1.4)
ax.axhline(0, color=st.TEXT, lw=0.6)
for d, v in price.groupby(day).mean().items():
    ax.annotate(f"{v:.0f}", (d + pd.Timedelta("12h"), price.max() * 1.02), ha="center", fontsize=7.5)
ax.set_ylim(min(price.min(), 0) - 5, price.max() * 1.12)
ax.set_title(f"Day-ahead price DE-LU, test week, model, EUR/MWh   (week mean {price.mean():.1f}, "
             f"{int((price < 0).sum())} negative hours; daily means on top)", loc="left", fontsize=9)
ax = axes[1]
ax.stackplot(local, (curt_tech / 1e3).T.values, colors=[st.GROUPS[t] for t in VRES], lw=0)
ax.step(local, curt / 1e3, where="post", color=st.TEXT, lw=0.8)
ax.set_title(f"Grid-caused curtailment of wind and solar, model, GW   (week {curt.sum() / 1e3:.0f} GWh)",
             loc="left", fontsize=9)
st.legend_squares(ax, [(st.GROUPS[t], t) for t in VRES] + [(st.TEXT, "Handed-in total")], loc="upper left",
                  ncol=4)
ax.xaxis.set_major_locator(mdates.DayLocator())
ax.xaxis.set_major_formatter(mdates.DateFormatter("%a %d %b"))
for a in axes:
    a.margins(x=0)
fig.savefig(OUT / "price_curtailment.png", dpi=300)
plt.close(fig)

# --- figure 2: generation mix per day ----------------------------------------------------------
dsup = supply.groupby(day.values).sum() / 1e3
fig, ax = plt.subplots(figsize=(8.6, 4.4))
x = np.arange(len(dsup))
st.stacked_bars(ax, x, dsup, totals=True)
ax.plot(x, load.groupby(day.values).sum().values / 1e3, color=st.TEXT, lw=0, marker="_", ms=26, mew=2)
ax.set_xticks(x, [d.strftime("%a\n%d") for d in dsup.index])
ax.set_title("Supply in Germany per day by technology, test week, model, GWh\n"
             "(black dash: German load; the rest is exported or stored)", loc="left", fontsize=9)
st.legend_squares(ax, [(st.GROUPS.get(c, "#d4d4d4"), c) for c in dsup.columns[::-1]],
                  loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=7.5)
fig.savefig(OUT / "generation_mix.png", dpi=300)
plt.close(fig)

# --- figure 2b: trade (own figure; countries need no colour code) ---------------------------------
dtr = trade.groupby(day.values).sum() / 1e3
fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.6), gridspec_kw={"width_ratios": [1.6, 1]})
ax = axes[0]
x = np.arange(len(dtr))
net = dtr.sum(axis=1).values
st.bars(ax, x, net, color=st.BLUE, fmt="{:,.0f}")
ax.axhline(0, color=st.TEXT, lw=0.6)
ax.set_xticks(x, [d.strftime("%a\n%d") for d in dtr.index])
ax.set_ylim(min(net.min(), 0) * 1.4 - 10, net.max() * 1.18)
ax.set_title("Net export of DE-LU per day, GWh\n(test week, model; below zero: import)", loc="left", fontsize=9)
ax = axes[1]
wk = (trade.sum() / 1e3).sort_values()
y = np.arange(len(wk))
ax.barh(y, wk.values, color=[st.BLUE if v > 0 else st.NEUTRAL for v in wk.values], height=0.62, lw=0)
for yi, v in zip(y, wk.values):
    ax.annotate(f"{v:,.0f}", (v, yi), xytext=(4 if v >= 0 else -4, 0), textcoords="offset points",
                ha="left" if v >= 0 else "right", va="center", fontsize=7.5)
ax.axvline(0, color=st.TEXT, lw=0.6)
ax.set_yticks(y, wk.index)
ax.grid(axis="y", visible=False)
ax.grid(axis="x", visible=True)
lo, hi = wk.min(), wk.max()
ax.set_xlim(min(lo, 0) * 1.35 - 20, hi * 1.25)
ax.set_title("Net export per neighbour, week, GWh\n(blue: export from DE-LU, grey: import)", loc="left",
             fontsize=9)
fig.savefig(OUT / "trade.png", dpi=300)
plt.close(fig)

# --- figure 3: price duration against the training weeks -----------------------------------------
fig, ax = plt.subplots(figsize=(6.4, 3.8))
for w, label in [("2025-01-06", "January"), ("2025-06-23", "June")]:
    pr = pd.read_csv(ROOT / f"results/de-backcast-2025/backcast/weeks/{w}/predictions.csv")
    h = np.linspace(0, 100, len(pr))
    ax.plot(h, np.sort(pr.price_observed.values)[::-1], color=st.NEUTRAL, lw=1.0, ls="--")
    ax.plot(h, np.sort(pr.price_model.values)[::-1], color=st.NEUTRAL, lw=1.4)
    ax.annotate(label, (h[8], np.sort(pr.price_model.values)[::-1][8]), xytext=(4, 4),
                textcoords="offset points", fontsize=7.5, color=st.FAINT)
h = np.linspace(0, 100, len(price))
ax.plot(h, np.sort(price.values)[::-1], color=st.BLUE, lw=1.8)
ax.annotate("Test week (model)", (h[40], np.sort(price.values)[::-1][40]), xytext=(6, 6),
            textcoords="offset points", fontsize=7.5)
ax.axhline(0, color=st.TEXT, lw=0.6)
ax.set_xlabel("Share of hours, %")
ax.set_title("Hours sorted by price, EUR/MWh\n(grey: training weeks, solid model, dashed observed)",
             loc="left", fontsize=9)
fig.savefig(OUT / "price_duration.png", dpi=300)
plt.close(fig)

for f in ["comparison.png", "diagnosis.png"]:
    if (WDIR / f).exists():
        shutil.copy(WDIR / f, OUT / f)

# --- summary --------------------------------------------------------------------------------------
gen_tot = supply.sum() / 1e3
lines = [
    "# Test week 15-21 September 2025: model results",
    "",
    "Model only; the observed data of the test week is not available to the group and was not used.",
    f"Price and curtailment: the handed-in file `workshop/submission/{WEEK}.csv`.",
    "",
    "| | |", "|---|---|",
    f"| Mean price | {price.mean():.1f} EUR/MWh (min {price.min():.1f}, max {price.max():.1f}) |",
    f"| Negative-price hours | {int((price < 0).sum())} |",
    f"| Grid-caused curtailment | {curt.sum() / 1e3:.0f} GWh (peak {curt.max() / 1e3:.1f} GW) |",
    "| by technology* | " + ", ".join(f"{t} {v / 1e3:.0f} GWh" for t, v in curt_tech.sum().items()) + " |",
    f"| Load in Germany | {load.sum() / 1e6:.2f} TWh |",
    f"| Net export DE-LU | {net_export.sum() / 1e3:.0f} GWh (max export {net_export.max() / 1e3:.1f} GW, "
    f"max import {-net_export.min() / 1e3:.1f} GW) |",
    "| Largest supply | " + ", ".join(f"{k} {v:.0f}" for k, v in gen_tot.sort_values(ascending=False).head(5).items())
    + " GWh |",
    "| Price set by | " + ", ".join(f"{k} {v} h" for k, v in setter.value_counts().items()) + " |",
    "",
    "\\* Grid run minus market run per technology, each not below zero; the sum is a bit larger than the",
    "total, which is taken over all technologies together (the scored definition).",
    "",
    "## Per day",
    "",
    daily.round(1).to_markdown(),
]
(OUT / "summary.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
