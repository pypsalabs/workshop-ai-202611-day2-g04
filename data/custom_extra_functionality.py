# SPDX-FileCopyrightText: : 2023- The PyPSA-Eur Authors
#
# SPDX-License-Identifier: MIT

"""
Workshop hook, run after the model is built and before it is solved.

Both changes keep the optimisation problem the same; they only cut the memory
the solve needs, so it fits on laptops with 8 GB:

1. PyPSA writes the limits of every fixed-capacity component as two
   one-variable constraints per snapshot (``<Component>-fix-<attr>-lower/upper``).
   Here they become bounds on the variable itself, which removes about half of
   the rows the solver has to load. The shadow prices of these limits
   (``mu_lower``/``mu_upper`` of fixed components) are no longer reported.
2. The LP file handed to the solver goes next to the results instead of /tmp,
   which on many Linux systems lives in RAM.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

ZONE = {"DE", "LU"}  # bidding zone DE-LU
CORE_NEIGHBOURS = {"AT", "BE", "CZ", "FR", "NL", "PL"}
JAO_DIR = Path(__file__).resolve().parent / "backcast/jao"

# Day-ahead trade limits of DE-LU on borders outside Core, MW, constant.
# CH: ElCom, "ElCom in 2025: A brief overview" (May 2026), map of NTC as
#     annual average 2025: 3867 and 1146 MW on the DE box; read as DE->CH
#     3867, CH->DE 1146 (direction not labelled in the map; check).
# DK: assumption, 2500 MW each way on DE-DK1 (no keyless source found;
#     ENTSO-E Transparency "offered capacity" would give hourly values).
#     DE-DK2 (Kontek, 600 MW) is a link in the model and already limited.
NON_CORE_LIMITS = {  # neighbour bus prefix: (max export from DE, max import into DE)
    "CH": (3867.0, 1146.0),
    "DK0": (2500.0, 2500.0),
}


def fix_constraints_to_bounds(m):
    """Turn single-variable '-fix-' constraints into variable bounds; return rows moved."""
    moved = 0
    for name in [k for k in m.constraints if "-fix-" in k]:
        comp, rest = name.split("-fix-", 1)
        attr, side = rest.rsplit("-", 1)
        vname = f"{comp}-{attr}"
        d = m.constraints[name].data
        if vname not in m.variables or d.sizes.get("_term", 1) != 1:
            continue  # e.g. lines with losses (p - loss): keep as constraints
        if not bool(((d.coeffs == 1) | (d.labels == -1)).all()):
            continue
        var = m.variables[vname]
        rhs = d.rhs.where(d.labels != -1)  # NaN where the constraint is masked
        if side == "lower":
            cur = var.lower
            rhs = rhs.reindex_like(cur)
            var.lower = xr.where(rhs.isnull(), cur, np.maximum(cur, rhs)).transpose(
                *cur.dims
            )
        else:
            cur = var.upper
            rhs = rhs.reindex_like(cur)
            var.upper = xr.where(rhs.isnull(), cur, np.minimum(cur, rhs)).transpose(
                *cur.dims
            )
        moved += int((d.labels != -1).sum())
        m.remove_constraints(name)
    return moved


def custom_extra_functionality(n, snapshots, snakemake):
    """Keep the memory steps below; add your own constraints after them."""
    m = n.model
    rows = m.constraints.ncons
    moved = fix_constraints_to_bounds(m)
    print(f"Moved {moved:,} of {rows:,} rows to variable bounds", flush=True)

    if snakemake is not None:
        solver_dir = Path(snakemake.output[0]).parent.parent / "solver_tmp"
        solver_dir.mkdir(parents=True, exist_ok=True)
        m._solver_dir = solver_dir

    # Your own constraints go here, e.g. m.add_constraints(...).
    if DAILY_PHS_CYCLE:
        add_daily_phs_cycle(n, snapshots)
    if snakemake is not None and "week" in snakemake.wildcards.keys():
        add_core_net_position_limit(n, snapshots, snakemake.wildcards.week)
        add_core_limits_all_zones(n, snapshots, snakemake.wildcards.week)
        add_non_core_limits(n)
        add_maxbex_limits(n, snapshots, snakemake.wildcards.week)


# Pumped storage runs in daily cycles: each day-ahead auction clears one day,
# and plants pump at night or midday and generate in the evening of the same
# day. Solved as one window with perfect foresight and a cyclic level, the
# model instead shifts energy from a windy Monday to an expensive Thursday,
# and the storage then sets the price on the windy day at roughly
# efficiency x the later price (6 Jan 2025: model 45-78, observed 26-36
# EUR/MWh). Here every PHS unit ends each local day at the level it ends the
# window with. Reservoir hydro is left free (it does shift over weeks).
DAILY_PHS_CYCLE = True


def add_daily_phs_cycle(n, snapshots):
    m = n.model
    su = n.storage_units
    phs = su.index[su.carrier == "PHS"]
    var = "StorageUnit-state_of_charge"
    if len(phs) == 0 or var not in m.variables:
        return
    soc = m.variables[var]
    dim = [d for d in soc.dims if d != "snapshot"][0]
    phs = phs.intersection(soc.indexes[dim])
    local = pd.DatetimeIndex(snapshots).tz_localize("UTC").tz_convert("Europe/Berlin")
    day_ends = pd.DatetimeIndex(snapshots)[local.hour == 23]
    last = snapshots[-1]
    day_ends = day_ends[day_ends != last]
    s = soc.sel({dim: list(phs)})
    for t in day_ends:
        m.add_constraints(s.sel(snapshot=t) == s.sel(snapshot=last),
                          name=f"phs-daily-cycle-{pd.Timestamp(t):%Y%m%d}")
    print(f"Daily cycle for {len(phs)} PHS units at {len(day_ends)} day ends", flush=True)


CORE_ZONES = {"DE": {"DE", "LU"}, "AT": {"AT"}, "BE": {"BE"}, "CZ": {"CZ"},
              "FR": {"FR"}, "NL": {"NL"}, "PL": {"PL"}}


def add_core_limits_all_zones(n, snapshots, week):
    """Net position of every other Core zone in the model towards the Core
    zones, inside JAO's maxNetPos limits (same file as for DE-LU)."""
    lim = pd.read_csv(JAO_DIR / f"maxNetPos_{week}.csv", index_col=0, parse_dates=True)
    lim = lim.reindex(snapshots).interpolate().bfill().ffill()
    m = n.model
    country = n.buses.country
    zone_of = {c: z for z, cs in CORE_ZONES.items() for c in cs}
    for z, members in CORE_ZONES.items():
        if z == "DE":
            continue  # add_core_net_position_limit
        others = {c for c in zone_of if zone_of[c] != z}
        export = 0
        for comp, var in [("Line", "Line-s"), ("Link", "Link-p")]:
            df = n.static(comp)
            if df.empty or var not in m.variables:
                continue
            c0, c1 = df.bus0.map(country), df.bus1.map(country)
            v = m.variables[var]
            dim = [d for d in v.dims if d != "snapshot"][0]
            out = df.index[c0.isin(members) & c1.isin(others)].intersection(v.indexes[dim])
            inn = df.index[c1.isin(members) & c0.isin(others)].intersection(v.indexes[dim])
            if len(out):
                export = export + v.sel({dim: list(out)}).sum(dim)
            if len(inn):
                export = export - v.sel({dim: list(inn)}).sum(dim)
        if isinstance(export, int):
            continue
        # JAO sign: positive net position = export (Core handbook v2.2, ALEGrO
        # note), so max{z} limits the export and -min{z} the import.
        max_exp = xr.DataArray(lim[f"max{z}"].values, coords={"snapshot": snapshots})
        max_imp = xr.DataArray(-lim[f"min{z}"].values, coords={"snapshot": snapshots})
        m.add_constraints(export <= max_exp, name=f"core-netpos-{z}-export-limit")
        m.add_constraints(export >= -max_imp, name=f"core-netpos-{z}-import-limit")


def zone_export(n, neighbour):
    """Linear expression: flow from DE-LU to buses whose name starts with
    ``neighbour`` (positive = export from DE-LU), per snapshot."""
    m = n.model
    country = n.buses.country
    export = 0
    for comp, var in [("Line", "Line-s"), ("Link", "Link-p")]:
        df = n.static(comp)
        if df.empty or var not in m.variables:
            continue
        z0, z1 = df.bus0.map(country).isin(ZONE), df.bus1.map(country).isin(ZONE)
        out = df.index[z0 & neighbour(df.bus1)]
        inn = df.index[z1 & neighbour(df.bus0)]
        v = m.variables[var]
        dim = [d for d in v.dims if d != "snapshot"][0]
        out = out.intersection(v.indexes[dim])
        inn = inn.intersection(v.indexes[dim])
        if len(out):
            export = export + v.sel({dim: list(out)}).sum(dim)
        if len(inn):
            export = export - v.sel({dim: list(inn)}).sum(dim)
    return export


def add_non_core_limits(n):
    """Bilateral limits of DE-LU on its non-Core borders (NON_CORE_LIMITS)."""
    for prefix, (max_exp, max_imp) in NON_CORE_LIMITS.items():
        export = zone_export(n, lambda b, p=prefix: b.str.startswith(p))
        if isinstance(export, int):
            continue
        n.model.add_constraints(export <= max_exp, name=f"border-{prefix}-export-limit")
        n.model.add_constraints(export >= -max_imp, name=f"border-{prefix}-import-limit")


def add_core_net_position_limit(n, snapshots, week):
    """Keep the DE-LU net position towards the Core neighbours inside the
    flow-based limits JAO published for the day-ahead auction (maxNetPos,
    fetched by workshop/fetch_jao_netpos.py). JAO sign: positive = export."""
    fn = JAO_DIR / f"maxNetPos_{week}.csv"
    if not fn.exists():
        raise FileNotFoundError(
            f"{fn} missing: run `pixi run python workshop/fetch_jao_netpos.py {week}`"
        )
    lim = pd.read_csv(fn, index_col=0, parse_dates=True).reindex(snapshots)
    lim = lim[["minDE", "maxDE"]].interpolate().bfill().ffill()

    m = n.model
    country = n.buses.country
    export = 0
    for comp, var in [("Line", "Line-s"), ("Link", "Link-p")]:
        df = n.static(comp)
        if df.empty or var not in m.variables:
            continue
        c0, c1 = df.bus0.map(country), df.bus1.map(country)
        out = df.index[c0.isin(ZONE) & c1.isin(CORE_NEIGHBOURS)]
        inn = df.index[c1.isin(ZONE) & c0.isin(CORE_NEIGHBOURS)]
        v = m.variables[var]
        dim = [d for d in v.dims if d != "snapshot"][0]
        out = out.intersection(v.indexes[dim])
        inn = inn.intersection(v.indexes[dim])
        if len(out):
            export = export + v.sel({dim: list(out)}).sum(dim)
        if len(inn):
            export = export - v.sel({dim: list(inn)}).sum(dim)
    # JAO sign: positive net position = export, so maxDE limits the export.
    max_export = xr.DataArray(lim.maxDE.values, coords={"snapshot": snapshots})
    max_import = xr.DataArray(-lim.minDE.values, coords={"snapshot": snapshots})
    m.add_constraints(export <= max_export, name="core-netpos-export-limit")
    m.add_constraints(export >= -max_import, name="core-netpos-import-limit")
    print(f"Core net position limit for DE-LU, week {week}: export "
          f"{max_export.min().item():.0f}-{max_export.max().item():.0f} MW", flush=True)


def add_maxbex_limits(n, snapshots, week):
    """Flow between DE-LU and each Core neighbour, per direction, inside JAO's
    maximum bilateral exchange (MaxBex) of that hour, published for the
    day-ahead auction (workshop/fetch_jao_maxbex.py).

    MaxBex is the largest exchange between two zones the flow-based domain
    allows while all other exchanges are zero, so it is an upper bound on
    what can be traded over one border. maxNetPos alone lets the model push,
    for example, 4.8 GW into Poland where MaxBex DE->PL is 3.0 GW. The model's
    physical border flow stands in for the commercial exchange."""
    fn = JAO_DIR / f"maxBex_{week}.csv"
    if not fn.exists():
        raise FileNotFoundError(
            f"{fn} missing: run `pixi run python workshop/fetch_jao_maxbex.py {week}`"
        )
    lim = pd.read_csv(fn, index_col=0, parse_dates=True).reindex(snapshots)
    lim = lim.interpolate().bfill().ffill()
    country = n.buses.country
    for x in sorted(CORE_NEIGHBOURS):
        export = zone_export(n, lambda b, x=x: b.map(country) == x)
        if isinstance(export, int):
            continue
        out = xr.DataArray(lim[f"DE_{x}"].values, coords={"snapshot": snapshots})
        inn = xr.DataArray(lim[f"{x}_DE"].values, coords={"snapshot": snapshots})
        n.model.add_constraints(export <= out, name=f"maxbex-DE-{x}")
        n.model.add_constraints(export >= -inn, name=f"maxbex-{x}-DE")
    # The same on the Core borders between the neighbours.
    for a, b in MAXBEX_OTHER_BORDERS:
        flow = zone_flow(n, {a}, {b})
        if isinstance(flow, int):
            continue
        ab = xr.DataArray(lim[f"{a}_{b}"].values, coords={"snapshot": snapshots})
        ba = xr.DataArray(lim[f"{b}_{a}"].values, coords={"snapshot": snapshots})
        n.model.add_constraints(flow <= ab, name=f"maxbex-{a}-{b}")
        n.model.add_constraints(flow >= -ba, name=f"maxbex-{b}-{a}")


MAXBEX_OTHER_BORDERS = [("AT", "CZ"), ("BE", "FR"), ("BE", "NL"), ("CZ", "PL")]


def zone_flow(n, za, zb):
    """Linear expression: flow from countries ``za`` to countries ``zb`` over
    the lines and links that connect them directly, per snapshot."""
    m = n.model
    country = n.buses.country
    flow = 0
    for comp, var in [("Line", "Line-s"), ("Link", "Link-p")]:
        df = n.static(comp)
        if df.empty or var not in m.variables:
            continue
        c0, c1 = df.bus0.map(country), df.bus1.map(country)
        out = df.index[c0.isin(za) & c1.isin(zb)]
        inn = df.index[c0.isin(zb) & c1.isin(za)]
        v = m.variables[var]
        dim = [d for d in v.dims if d != "snapshot"][0]
        out = out.intersection(v.indexes[dim])
        inn = inn.intersection(v.indexes[dim])
        if len(out):
            flow = flow + v.sel({dim: list(out)}).sum(dim)
        if len(inn):
            flow = flow - v.sel({dim: list(inn)}).sum(dim)
    return flow
