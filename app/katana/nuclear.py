"""Nuclear data and reaction-rate input."""

from __future__ import annotations

import math

import numpy as np

# Activation products followed by the model.
#   half_life [s]; rr_column = column of the reaction-rate table (MCNP, JSI TRIGA model)
NUCLIDES = {
    "N16": {"half_life": 7.13, "rr_column": "N16RR", "reaction": "16O(n,p)16N", "label": "$^{16}$N"},
    "N17": {"half_life": 4.17, "rr_column": "N17RR", "reaction": "17O(n,p)17N", "label": "$^{17}$N"},
    "O19": {"half_life": 26.88, "rr_column": "O19RR", "reaction": "18O(n,g)19O", "label": "$^{19}$O"},
}


def decay_constant(nuclide):
    return math.log(2.0) / NUCLIDES[nuclide]["half_life"]


def load_reaction_rates(path, nuclides, n_columns):
    """Load per-position reaction rates from the WACT_RR table.

    The table has one row per position along the irradiation snail (22 rows) and
    one column per nuclide. Values are reaction rates per cm^3 per second,
    normalised to 1 MW reactor power (this is what makes 250 kW steady-state
    operation reproduce the published validation, ~3000 Bq of N-17 at 0.5 l/s).

    Returns array (n_nuclides, n_columns).
    """
    import pandas as pd

    if str(path).lower().endswith((".xlsx", ".xls")):
        table = pd.read_excel(path)
    else:
        table = pd.read_csv(path, sep=None, engine="python")
    rr = np.zeros((len(nuclides), n_columns))
    for i, n in enumerate(nuclides):
        col = NUCLIDES[n]["rr_column"]
        if col not in table.columns:
            raise ValueError(f"Reaction-rate file '{path}' has no column '{col}' for {n}.")
        values = table[col].to_numpy(dtype=float)
        if len(values) != n_columns:
            raise ValueError(
                f"Reaction-rate column '{col}' has {len(values)} rows; the irradiation snail has {n_columns} positions."
            )
        if np.any(~np.isfinite(values)) or np.any(values < 0):
            raise ValueError(f"Reaction-rate column '{col}' contains negative or missing values.")
        rr[i] = values
    return rr
