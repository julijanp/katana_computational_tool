"""Transport-activation engine (vectorised over voxels and nuclides).

For each simulation step of length dt the specific activity A' of every voxel
is updated as in the KATANA model (README):

    A'(t+dt) = A'(t) exp(-lambda dt) + P(t) R (1 - exp(-lambda dt))

where the production term is non-zero only in the irradiation snail
(R = reaction rate per MW at that position, P = reactor power in MW).
Before the update the water is shifted along the ring by the number of
voxels pumped in that step (0 when the pump is off).
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from .nuclear import decay_constant


@dataclass
class SimulationResult:
    case: object
    nuclides: list
    activity_meas: np.ndarray   # (n_nuc, n_steps) Bq, measurement snail
    activity_irr: np.ndarray    # (n_nuc, n_steps) Bq, irradiation snail
    frame_steps: np.ndarray     # step indices of stored snail frames (may be empty)
    frames: np.ndarray          # (n_frames, n_nuc_frames, ring size) Bq per voxel, ring order
    frame_nuclides: list
    runtime_s: float

    def meas(self, nuclide):
        return self.activity_meas[self.nuclides.index(nuclide)]

    def frame(self, step, nuclide):
        """Voxel activities [Bq] of the whole ring at a stored step."""
        i = int(np.searchsorted(self.frame_steps, step))
        if i >= len(self.frame_steps) or self.frame_steps[i] != step:
            raise KeyError(f"step {step} was not stored")
        return self.frames[i, self.frame_nuclides.index(nuclide)]


def simulate(
    case,
    geometry,
    rr_by_column,
    nuclides,
    voxel_volume,
    legacy_v1_numerics=False,
    initial_state="empty",
    frame_steps=None,
    frame_nuclides=None,
):
    """Run one case.

    rr_by_column : (n_nuc, 22) reaction rates per MW for the selected nuclides.
    legacy_v1_numerics : reproduce v1 exactly, where the voxel entering the
        irradiation snail decayed twice in its entry step.
    initial_state : 'empty' (fresh water) or 'saturated' (irradiation snail at
        saturation for the power of the first step, rest of the loop decayed).
    frame_steps : optional step indices at which to store the voxel activities of
        the whole loop (for the GIF and the 3D plots).
    """
    t0 = time.perf_counter()
    g = geometry
    n_nuc = len(nuclides)
    n_steps = case.n_steps
    lam = np.array([decay_constant(n) for n in nuclides])[:, None]
    d = np.exp(-lam * case.dt)                                    # (n_nuc, 1)
    prod = g.irradiation_rates(rr_by_column) * (1.0 - d)          # (n_nuc, 132) per MW
    power = np.asarray(case.power_mw, dtype=float)
    shifts = np.asarray(case.shifts, dtype=np.int64)

    x = np.zeros((n_nuc, g.size))
    if initial_state == "saturated":
        x[:, g.irr] = power[0] * g.irradiation_rates(rr_by_column)

    a_meas = np.empty((n_nuc, n_steps))
    a_irr = np.empty((n_nuc, n_steps))
    irr, meas = g.irr, g.meas

    if frame_steps is None:
        frame_steps = np.array([], dtype=int)
    frame_steps = np.unique(np.asarray(frame_steps, dtype=int))
    frame_nuclides = list(frame_nuclides or [])
    fidx = [nuclides.index(n) for n in frame_nuclides]
    frames = np.empty((len(frame_steps), len(fidx), g.size))
    want = np.zeros(n_steps, dtype=bool)
    want[frame_steps[(frame_steps >= 0) & (frame_steps < n_steps)]] = True
    k_frame = 0

    for f in range(n_steps):
        k = shifts[f]
        if k:
            x = np.roll(x, k, axis=1)
            if legacy_v1_numerics:
                x[:, :k] *= d
        x *= d
        p = power[f]
        if p != 0.0:
            x[:, irr] += p * prod
        a_meas[:, f] = x[:, meas].sum(axis=1)
        a_irr[:, f] = x[:, irr].sum(axis=1)
        if want[f]:
            frames[k_frame] = x[fidx, :]
            k_frame += 1

    a_meas *= voxel_volume
    a_irr *= voxel_volume
    frames *= voxel_volume  # Bq per voxel
    return SimulationResult(
        case=case,
        nuclides=list(nuclides),
        activity_meas=a_meas,
        activity_irr=a_irr,
        frame_steps=frame_steps,
        frames=frames,
        frame_nuclides=frame_nuclides,
        runtime_s=time.perf_counter() - t0,
    )
