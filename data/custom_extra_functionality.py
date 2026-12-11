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
    if snakemake is not None and "week" in snakemake.wildcards.keys():
        add_core_net_position_limit(n, snapshots, snakemake.wildcards.week)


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
    max_export = xr.DataArray(-lim.minDE.values, coords={"snapshot": snapshots})
    max_import = xr.DataArray(lim.maxDE.values, coords={"snapshot": snapshots})
    m.add_constraints(export <= max_export, name="core-netpos-export-limit")
    m.add_constraints(export >= -max_import, name="core-netpos-import-limit")
    print(f"Core net position limit for DE-LU, week {week}: export "
          f"{max_export.min().item():.0f}-{max_export.max().item():.0f} MW", flush=True)
