"""Irradiation (reactor power) and flow scenarios on the simulation time grid.

Simulation step ``f`` covers the time interval [f*dt, (f+1)*dt). Every
scenario quantity is reduced to one value per step:

* ``power_mw[f]``  - mean reactor power during the step [MW]
* ``flow[f]``      - mean volumetric flow during the step [cm^3/s]
* ``shifts[f]``    - whole voxels moved during the step (volume conserving:
                     the fractional remainder is carried to the next step)

With a constant flow Q and ``time_step = auto`` (dt = V_voxel / Q) the water
moves exactly one voxel per step, which is the v1 scheme.
"""

from __future__ import annotations

import math
import os
import warnings
from dataclasses import dataclass, field

import numpy as np

from .config import FLOW_UNITS, POWER_UNITS, resolve_path

_EPS = 1e-9


# --------------------------------------------------------------------------
# Generic helpers
# --------------------------------------------------------------------------
def read_xy(path, time_column="", value_column="", what="data"):
    """Read two columns (time, value) from csv / txt / xlsx.

    Columns are chosen by name when given, otherwise the first two numeric
    columns are used. Delimiter (comma, semicolon, tab, whitespace) and the
    presence of a header row are detected automatically.
    """
    import pandas as pd

    if str(path).lower().endswith((".xlsx", ".xls")):
        df = pd.read_excel(path)
    else:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            head = [next(f, "") for _ in range(5)]
        sample = "".join(head)
        sep = "," if "," in sample else ";" if ";" in sample else "\t" if "\t" in sample else r"\s+"
        first = [s for s in (head[0].strip().split(sep) if sep != r"\s+" else head[0].split()) if s]
        has_header = any(not _is_number(s) for s in first)
        df = pd.read_csv(path, sep=sep, header=0 if has_header else None, engine="python")
        if not has_header:
            df.columns = [f"col{i}" for i in range(df.shape[1])]
    df.columns = [str(c).strip() for c in df.columns]

    def pick(name, fallback_index):
        if name:
            if name in df.columns:
                return df[name]
            warnings.warn(f"{what}: column '{name}' not in {list(df.columns)}; using column {fallback_index + 1}.")
        numeric = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
        if len(numeric) <= fallback_index:
            raise ValueError(f"{what} file '{path}' needs at least two numeric columns (time, value).")
        return df[numeric[fallback_index]]

    t = pd.to_numeric(pick(time_column, 0), errors="coerce").to_numpy(dtype=float)
    y = pd.to_numeric(pick(value_column, 1), errors="coerce").to_numpy(dtype=float)
    ok = np.isfinite(t) & np.isfinite(y)
    t, y = t[ok], y[ok]
    if len(t) < 2:
        raise ValueError(f"{what} file '{path}' has fewer than two valid rows.")
    order = np.argsort(t, kind="stable")
    return t[order], y[order]


def _is_number(s):
    try:
        float(s)
        return True
    except ValueError:
        return False


def step_average(ts, ys, dt, n_steps, outside="hold"):
    """Mean of a sampled signal over each simulation step [f*dt, (f+1)*dt).

    Densely sampled signals (sample spacing < dt/4, e.g. the 20 kHz pulse
    recorder) are integrated exactly over every step via the cumulative
    trapezoidal integral, so the deposited energy is conserved. Sparse
    signals (e.g. a 1 Hz flowmeter log) are linearly interpolated with 8
    sub-samples per step. Outside the data range the signal is held at its
    edge value (``outside='hold'``) or set to zero (``outside='zero'``).
    """
    ts = np.asarray(ts, dtype=float)
    ys = np.asarray(ys, dtype=float)
    edges = np.arange(n_steps + 1) * dt
    spacing = np.median(np.diff(ts)) if len(ts) > 1 else math.inf

    if spacing < dt / 4.0:
        cum = np.concatenate(([0.0], np.cumsum(0.5 * (ys[1:] + ys[:-1]) * np.diff(ts))))
        c = np.interp(edges, ts, cum)
        if outside == "hold":
            c = np.where(edges < ts[0], (edges - ts[0]) * ys[0], c)
            c = np.where(edges > ts[-1], cum[-1] + (edges - ts[-1]) * ys[-1], c)
        return np.diff(c) / dt

    left, right = (0.0, 0.0) if outside == "zero" else (None, None)
    sub = 8
    tt = (np.arange(n_steps)[:, None] + (np.arange(sub)[None, :] + 0.5) / sub) * dt
    return np.interp(tt, ts, ys, left=left, right=right).mean(axis=1)


def shifts_from_flow(flow, dt, voxel_volume):
    """Whole voxels moved in each step; the remainder carries over (volume conserving)."""
    cum = np.cumsum(np.asarray(flow) * dt / voxel_volume)
    whole = np.floor(cum + _EPS).astype(np.int64)
    return np.diff(np.concatenate(([0], whole)))


def schedule_mask(intervals, dt, n_steps):
    """Pump on during step f if the step midpoint lies inside any [start, stop) interval."""
    mids = (np.arange(n_steps) + 0.5) * dt
    on = np.zeros(n_steps, dtype=bool)
    for a, b in intervals:
        on |= (mids >= a) & (mids < b)
    return on


# --------------------------------------------------------------------------
# Power sources
# --------------------------------------------------------------------------
@dataclass
class PowerSource:
    kind: str                       # steady | pulse | power_file
    label: str
    constant_mw: float = 0.0        # steady
    t: np.ndarray = None            # sampled sources: time [s] (already offset)
    p_mw: np.ndarray = None         # sampled sources: power [MW]
    outside: str = "hold"
    pulse_id: str = None
    raw: dict = field(default_factory=dict)  # extra data for plots

    def on_grid(self, dt, n_steps):
        if self.kind == "steady":
            return np.full(n_steps, self.constant_mw)
        return step_average(self.t, self.p_mw, dt, n_steps, outside=self.outside)


def load_pulse(cfg, pulse_id):
    """TRIGA pulse recorder file -> baseline-corrected, moving-averaged power in MW."""
    import pandas as pd

    path = resolve_path(cfg, cfg.pulse_file_pattern.replace("{ID}", pulse_id))
    data = pd.read_csv(path, sep=r"\s+", header=None, usecols=[0], names=["Power"], engine="c")
    power = data["Power"].to_numpy(dtype=float)
    nb = min(cfg.pulse_baseline_samples, len(power))
    baseline = float(np.mean(power[:nb])) if nb > 0 else 0.0
    power = power - baseline
    ma = pd.Series(power).rolling(cfg.MA2_TRIGA).mean().to_numpy()
    t = cfg.pulse_time_offset + np.arange(len(power)) / cfg.freq_TRIGA
    ok = np.isfinite(ma)
    p_mw = ma[ok] * cfg.pulse_power_scale
    src = PowerSource(
        kind="pulse",
        label=f"pulse {pulse_id}",
        t=t[ok],
        p_mw=p_mw,
        outside="zero",
        pulse_id=pulse_id,
        raw={"t": t, "signal": power, "ma": ma, "baseline": baseline, "path": path},
    )
    i_max = int(np.nanargmax(ma))
    src.raw.update(
        peak_signal=float(ma[i_max]),
        peak_time=float(t[i_max]),
        energy_mws=float(np.nansum(ma) / cfg.freq_TRIGA * cfg.pulse_power_scale),
    )
    return src


def load_power_sources(cfg):
    scen = cfg.irradiation_scenario
    if scen == "steady":
        return [PowerSource(kind="steady", label=f"{cfg.reactor_power:g} kW", constant_mw=cfg.reactor_power / 1000.0)]
    if scen == "pulse":
        cache = {}
        out = []
        for pid in cfg.ID_TRIGA:
            if pid not in cache:
                cache[pid] = load_pulse(cfg, pid)
            out.append(cache[pid])
        return out
    path = resolve_path(cfg, cfg.power_file)
    t, p = read_xy(path, cfg.power_time_column, cfg.power_value_column, what="power")
    return [
        PowerSource(
            kind="power_file",
            label=os.path.basename(path),
            t=t + cfg.power_time_offset,
            p_mw=p * POWER_UNITS[cfg.power_file_units],
            outside="hold",
            raw={"path": path},
        )
    ]


# --------------------------------------------------------------------------
# Flow sources
# --------------------------------------------------------------------------
@dataclass
class FlowSource:
    kind: str                     # constant | file
    label: str
    rate: float = None            # constant flow during pump-on [cm^3/s]
    t: np.ndarray = None
    q: np.ndarray = None          # file flow [cm^3/s]
    raw: dict = field(default_factory=dict)

    @property
    def reference_rate(self):
        return self.rate if self.kind == "constant" else float(np.max(self.q))


def load_flow_sources(cfg):
    if cfg.flow_file:
        path = resolve_path(cfg, cfg.flow_file)
        t, q = read_xy(path, cfg.flow_time_column, cfg.flow_value_column, what="flow")
        q = np.clip(q * FLOW_UNITS[cfg.flow_file_units], 0.0, None)
        if np.max(q) <= 0 and cfg.time_step == "auto":
            raise ValueError("Flow file has no positive flow; set an explicit 'time_step'.")
        return [FlowSource(kind="file", label=os.path.basename(path), t=t + cfg.flow_time_offset, q=q, raw={"path": path})]
    return [FlowSource(kind="constant", label=f"{q:g} cm3/s", rate=q) for q in cfg.flow_rate_ramp]


# --------------------------------------------------------------------------
# Cases
# --------------------------------------------------------------------------
@dataclass
class Case:
    index: int
    label: str
    flow_source: FlowSource
    power_source: PowerSource
    dt: float
    n_steps: int
    t: np.ndarray          # time at the end of each step [s]
    flow: np.ndarray       # cm^3/s per step
    shifts: np.ndarray     # voxels moved per step
    power_mw: np.ndarray   # MW per step

    @property
    def pump_on(self):
        return self.flow > 0


def _case_label(fs, ps):
    lab = f"Q{fs.rate:g}" if fs.kind == "constant" else "flowfile"
    if ps.kind == "pulse":
        lab += f"_pulse{ps.pulse_id}"
    return lab.replace(".", "p")


def build_cases(cfg):
    flows = load_flow_sources(cfg)
    powers = load_power_sources(cfg)
    n = max(len(flows), len(powers))
    flows = flows * n if len(flows) == 1 else flows
    powers = powers * n if len(powers) == 1 else powers

    pairs, seen = [], set()
    for fs, ps in zip(flows, powers):
        key = (fs.kind, fs.rate, fs.label, ps.kind, ps.label)
        if key in seen:
            warnings.warn(f"Duplicate case ({fs.label}, {ps.label}) skipped.")
            continue
        seen.add(key)
        pairs.append((fs, ps))

    cases = []
    labels = set()
    for i, (fs, ps) in enumerate(pairs):
        dt = cfg.time_step if cfg.time_step != "auto" else cfg.voxel_volume / fs.reference_rate
        if cfg.simulation_time is not None:
            n_steps = int(math.ceil(cfg.simulation_time / dt - _EPS))
        else:
            n_steps = int(cfg.Nmoves)

        if fs.kind == "file":
            flow = step_average(fs.t, fs.q, dt, n_steps, outside="hold")
            flow = np.clip(flow, 0.0, None)
        else:
            if cfg.pump_schedule is not None:
                on = schedule_mask(cfg.pump_schedule, dt, n_steps)
            elif cfg.pump_start is not None:
                f = np.arange(n_steps)
                on = (f > cfg.pump_start) & (f < cfg.pump_stop)  # v1 semantics, in steps
            else:
                on = np.ones(n_steps, dtype=bool)
            flow = np.where(on, fs.rate, 0.0)

        shifts = shifts_from_flow(flow, dt, cfg.voxel_volume)
        if shifts.max(initial=0) > 1:
            warnings.warn(
                f"Case {i}: up to {shifts.max()} voxels move in one step (dt = {dt:.4g} s). "
                "Use a smaller 'time_step' for full spatial resolution."
            )
        label = _case_label(fs, ps)
        if label in labels:
            label = f"{label}_{i}"
        labels.add(label)
        cases.append(
            Case(
                index=i,
                label=label,
                flow_source=fs,
                power_source=ps,
                dt=dt,
                n_steps=n_steps,
                t=(np.arange(n_steps) + 1) * dt,
                flow=flow,
                shifts=shifts,
                power_mw=ps.on_grid(dt, n_steps),
            )
        )
    return cases
