"""Loop geometry as a single ring of voxels in flow order.

The closed loop is unrolled into one 1-D array (the "ring"):

    [ irradiation snail | pipe 1 | measurement snail | pipe 2 + pump ]
      6 x 22 voxels       n1        6 x 22 voxels       n2 + n_pump

Water moves one ring position per voxel volume pumped, so transport is a
circular shift of the array. The snails are serpentines of 6 rows x 22
columns; the reaction rate depends on the column (distance to the core).
The flow order inside the snails is the same as in KATANA v1:

    irradiation snail: enters at [0, 21]; row 0 runs 21 -> 0, row 1 runs 0 -> 21, ...
                       leaves at [5, 21] into pipe 1
    measurement snail: enters at [0, 0];  row 0 runs 0 -> 21, row 1 runs 21 -> 0, ...
                       leaves at [5, 0] into pipe 2
"""

from __future__ import annotations

import numpy as np

SNAIL_ROWS = 6
SNAIL_COLS = 22


def _serpentine(first_row_ascending):
    """(row, col) pairs of a 6 x 22 serpentine in flow order."""
    order = []
    for r in range(SNAIL_ROWS):
        ascending = (r % 2 == 0) == first_row_ascending
        cols = range(SNAIL_COLS) if ascending else range(SNAIL_COLS - 1, -1, -1)
        order.extend((r, c) for c in cols)
    return np.array(order, dtype=int)


class LoopGeometry:
    def __init__(self, n_pipe1, n_pipe2, n_pump):
        self.n_snail = SNAIL_ROWS * SNAIL_COLS
        self.n_pipe1 = int(n_pipe1)
        self.n_return = int(n_pipe2) + int(n_pump)  # pipe 2 and pump volume (both only decay)
        self.n_pipe2 = int(n_pipe2)
        self.n_pump = int(n_pump)

        self.irr = slice(0, self.n_snail)
        self.pipe1 = slice(self.irr.stop, self.irr.stop + self.n_pipe1)
        self.meas = slice(self.pipe1.stop, self.pipe1.stop + self.n_snail)
        self.ret = slice(self.meas.stop, self.meas.stop + self.n_return)
        self.size = self.ret.stop

        self.irr_order = _serpentine(first_row_ascending=False)
        self.meas_order = _serpentine(first_row_ascending=True)
        # reaction-rate column index of each irradiation-snail ring position
        self.irr_columns = self.irr_order[:, 1]

    # -- mapping helpers ---------------------------------------------------
    def irradiation_rates(self, rr_by_column):
        """(n_nuc, 22) reaction rates -> (n_nuc, 132) in ring order."""
        return rr_by_column[:, self.irr_columns]

    @staticmethod
    def _to_grid(values, order):
        grid = np.zeros(values.shape[:-1] + (SNAIL_ROWS, SNAIL_COLS))
        grid[..., order[:, 0], order[:, 1]] = values
        return grid

    def meas_to_grid(self, values):
        """Measurement-snail values -> (..., 6, 22) grid as in the v1 matrices.

        Accepts either the 132 snail voxels or the whole ring (last axis)."""
        if values.shape[-1] == self.size:
            values = values[..., self.meas]
        return self._to_grid(values, self.meas_order)

    def irr_to_grid(self, values):
        """Irradiation-snail values (132 voxels or whole ring) -> (..., 6, 22) grid."""
        if values.shape[-1] == self.size:
            values = values[..., self.irr]
        return self._to_grid(values, self.irr_order)

    def volumes_l(self, voxel_volume):
        v = voxel_volume / 1000.0
        return {
            "irradiation snail": self.n_snail * v,
            "pipe 1": self.n_pipe1 * v,
            "measurement snail": self.n_snail * v,
            "pipe 2": self.n_pipe2 * v,
            "pump": self.n_pump * v,
            "total": self.size * v,
        }

    def transit_times(self, flow_rate, voxel_volume):
        """Transit time [s] through each section at a constant flow rate [cm^3/s]."""
        dt = voxel_volume / flow_rate
        return {
            "irradiation snail": self.n_snail * dt,
            "pipe 1 (irradiation -> measurement)": self.n_pipe1 * dt,
            "measurement snail": self.n_snail * dt,
            "return (pipe 2 + pump)": self.n_return * dt,
            "full loop": self.size * dt,
        }
