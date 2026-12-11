# SPDX-FileCopyrightText: Contributors to PyPSA-Eur <https://github.com/pypsa/pypsa-eur>
#
# SPDX-License-Identifier: MIT
"""
Diagnose a solved week: price, German supply mix and what sets the price.

Run:  pixi run python workshop/diagnose_week.py 2025-01-06

Reads the market run of the week and writes ``diagnosis.png`` next to it.
Panels:
1. Day-ahead price, model against observed.
2. Supply in Germany by technology group (market run), load and net imports.
3. Wind and solar in Germany: available against used in the market run.
4. Technology setting the model price each hour: the German unit (or
   import link) that is partly loaded and whose marginal cost equals the price.
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pypsa

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "workshop/plotstyle"))
import studystyle as st  # noqa: E402

week = sys.argv[1] if len(sys.argv) > 1 else "2025-01-06"
wdir = ROOT / f"results/de-backcast-2025/backcast/weeks/{week}"
n = pypsa.Network(wdir / "solved_market.nc")
pred = pd.read_csv(wdir / "predictions.csv", index_col=0, parse_dates=True)
sns = pred.index  # scored hours (UTC), without lead-in days

country = n.buses.country
g = n.generators
de_g = g.index[g.bus.map(country) == "DE"]
de_buses = n.buses.index[country == "DE"]

# --- supply in Germany by group --------------------------------------------
gen = n.generators_t.p[de_g].T.groupby(g.carrier[de_g]).sum().T
su = n.storage_units
de_su = su.index[su.bus.map(country) == "DE"]
sto = n.storage_units_t.p[de_su].T.groupby(su.carrier[de_su]).sum().T
supply = pd.concat([gen, sto.clip(lower=0)], axis=1)
supply = st.by_group(supply.T.groupby(level=0).sum()).T.loc[sns] / 1e3
supply = supply.loc[:, supply.abs().max() > 0.05]
shed = [c for c in supply.columns if "shed" in c.lower()]
supply = supply.drop(columns=shed)

loads = n.loads.index[n.loads.bus.map(country) == "DE"]
load = n.loads_t.p[loads].sum(axis=1).loc[sns] / 1e3
charge = (-sto.clip(upper=0)).sum(axis=1).loc[sns] / 1e3

# net imports over links and lines crossing the German border
imp = pd.Series(0.0, index=n.snapshots)
for c, (b0, b1) in {"Link": ("bus0", "bus1"), "Line": ("bus0", "bus1")}.items():
    df = n.static(c)
    p0 = n.dynamic(c)["p0"]
    in0 = df[b0].isin(de_buses)
    in1 = df[b1].isin(de_buses)
    cross_in = df.index[~in0 & in1].intersection(p0.columns)  # flow 0 -> 1 into DE
    cross_out = df.index[in0 & ~in1].intersection(p0.columns)
    if c == "Link":
        eff = df.efficiency
        imp += (p0[cross_in] * eff[cross_in]).sum(axis=1) - p0[cross_out].sum(axis=1)
    else:
        imp += p0[cross_in].sum(axis=1) - p0[cross_out].sum(axis=1)
imp = imp.loc[sns] / 1e3

# --- wind and solar: available against used ---------------------------------
vres = ["onwind", "offwind-ac", "offwind-dc", "offwind-float", "solar", "solar-hsat"]
v = de_g[g.carrier[de_g].isin(vres)]
avail = (n.generators_t.p_max_pu[v] * g.p_nom[v]).sum(axis=1).loc[sns] / 1e3
used = n.generators_t.p[v].sum(axis=1).loc[sns] / 1e3

# --- price setter -----------------------------------------------------------
price = pred.price_model
mc = n.get_switchable_as_dense("Generator", "marginal_cost")[de_g].loc[sns]
p = n.generators_t.p[de_g].loc[sns]
pmax = (n.generators_t.p_max_pu.reindex(columns=de_g).fillna(g.p_max_pu[de_g]) * g.p_nom[de_g]).loc[sns]
partial = (p > 1) & (p < pmax - 1)
close = (mc.sub(price, axis=0)).abs() < 1.0
setter = pd.Series("abroad or storage", index=sns)
for t in sns:
    cand = de_g[(partial.loc[t] & close.loc[t]).values]
    if len(cand):
        setter[t] = st.group(g.carrier[cand].value_counts().index[0])
    elif price[t] < 1:
        setter[t] = "surplus (price ~0)"

# --- figure -------------------------------------------------------------------
st.use()
fig, axes = plt.subplots(4, 1, figsize=(8.0, 9.2), sharex=True,
                         gridspec_kw={"height_ratios": [2.2, 3, 2, 0.6]})
x = pred.time_local.pipe(pd.to_datetime).values

ax = axes[0]
if "price_observed" in pred:  # missing for the test week
    ax.plot(x, pred.price_observed, color="#222222", lw=1.4, label="Observed")
ax.plot(x, price, color="#0072B2", lw=1.4, label="Model")
ax.axhline(0, color="#222222", lw=0.6)
ax.set_title(f"Day-ahead price, Germany, week of {week}, EUR/MWh", loc="left")
ax.legend(loc="upper right", frameon=False, ncol=2)

ax = axes[1]
cols = list(supply.columns)
ax.stackplot(x, supply.T.values, colors=[st.GROUPS.get(c, "#d4d4d4") for c in cols],
             linewidth=0)
ax.plot(x, load + charge, color="#222222", lw=1.2)
ax.set_title("Supply in Germany, market run, GW", loc="left")
items = [(st.GROUPS.get(c, "#d4d4d4"), c) for c in cols[::-1]]
leg = st.legend_squares(ax, items, loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=7.5)
ax.add_artist(leg)
ax.legend(handles=[plt.Line2D([], [], color="#222222", lw=1.2, label="Load (incl.\nstorage charging)")],
          loc="lower left", bbox_to_anchor=(1.0, 0.0), frameon=False, fontsize=7.5, borderaxespad=0)

ax = axes[2]
ax.plot(x, imp, color="#222222", lw=1.2)
ax.axhline(0, color="#222222", lw=0.6)
ax.fill_between(x, imp, 0, where=imp < 0, color=st.NEUTRAL, lw=0)
ax.set_title("Net imports into Germany, GW (below zero: exports)", loc="left")

ax = axes[3]
cats = list(dict.fromkeys(setter))
pal = {c: st.GROUPS.get(c, "#d4d4d4") for c in cats}
pal["abroad or storage"] = st.GROUPS["Other"]
pal["surplus (price ~0)"] = "#ffffff"
dx = np.diff(x).mean()
for c in cats:
    m = (setter == c).values
    ax.bar(x[m], 1, width=dx, color=pal[c], align="edge", lw=0)
ax.set_yticks([])
ax.grid(False)
ax.set_title("What sets the model price in Germany", loc="left")
st.legend_squares(ax, [(pal[c], c) for c in cats], loc="upper left", ncol=2,
                  bbox_to_anchor=(1.0, 1.6), fontsize=7, columnspacing=0.8)

import matplotlib.dates as mdates  # noqa: E402

for a in axes:
    a.margins(x=0)
axes[-1].xaxis.set_major_locator(mdates.DayLocator())
axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%a %d %b"))
fig.savefig(wdir / "diagnosis.png", dpi=300)
print(wdir / "diagnosis.png")

summary = pd.DataFrame({"price_obs": pred.get("price_observed"), "price_model": price,
                        "setter": setter, "net_import_gw": imp, "vres_avail_gw": avail,
                        "vres_used_gw": used, "load_gw": load})
summary.index = pred.time_local
print(summary.iloc[::6].round(1).to_string())
print(setter.value_counts())
