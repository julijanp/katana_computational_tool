"""Static figures (PNG)."""

from __future__ import annotations

import math
import os

import numpy as np

from .nuclear import NUCLIDES

# Categorical palette, fixed order (colour follows the entity, never its rank)
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
NUCLIDE_COLOR = {"N16": SERIES[0], "N17": SERIES[1], "O19": SERIES[2]}
TEXT = "#191919"
TEXT2 = "#666666"
GRID = "#dddddd"
SEQ_BLUE = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]


def style():
    import matplotlib as mpl

    mpl.rcParams.update(
        {
            "font.size": 13,
            "axes.labelsize": 13,
            "axes.titlesize": 14,
            "axes.edgecolor": TEXT2,
            "axes.labelcolor": TEXT,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.color": TEXT2,
            "ytick.color": TEXT2,
            "lines.linewidth": 2.0,
            "legend.frameon": False,
            "figure.dpi": 100,
            "savefig.dpi": 150,
            "savefig.bbox": "tight",
        }
    )


def case_color(i):
    return SERIES[i % len(SERIES)]


def case_legend(res):
    c = res.case
    fs, ps = c.flow_source, c.power_source
    lab = f"{fs.rate / 1000:.3g} l/s" if fs.kind == "constant" else fs.label
    if ps.kind == "pulse":
        lab += f", pulse {ps.pulse_id}"
    return lab


def _save(fig, out_dir, name, written):
    import matplotlib.pyplot as plt

    p = os.path.join(out_dir, name)
    fig.savefig(p)
    written.append(p)
    return fig


def plot_activity(cfg, results, nuclide, out_dir, written, xlim=None, suffix=""):
    import matplotlib.pyplot as plt

    from .outputs import uncertainty

    fig, ax = plt.subplots(figsize=(10, 6))
    u = uncertainty(cfg, nuclide)
    for res in results:
        a = res.meas(nuclide)
        col = case_color(res.case.index)
        ax.plot(res.case.t, a, color=col, label=case_legend(res))
        if u > 0:
            ax.fill_between(res.case.t, a * (1 - u), a * (1 + u), color=col, alpha=0.18, linewidth=0)
    if xlim:
        ax.set_xlim(*xlim)
        _autoscale_y(ax, results, nuclide, xlim, u)
    else:
        ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("t [s]")
    ax.set_ylabel(f"{NUCLIDES[nuclide]['label']} activity [Bq]")
    ax.set_title(f"Measurement snail: {NUCLIDES[nuclide]['label']}" + (f"  (band: ±{u:.0%} reaction rate)" if u else ""))
    if len(results) > 1:
        ax.legend()
    name = f"activity_{nuclide}{suffix}.png"
    return _save(fig, out_dir, name, written)


def _autoscale_y(ax, results, nuclide, xlim, u):
    top = 0.0
    for res in results:
        m = (res.case.t >= xlim[0]) & (res.case.t <= xlim[1])
        if m.any():
            top = max(top, float(res.meas(nuclide)[m].max()))
    if top > 0:
        ax.set_ylim(0, top * (1 + u) * 1.08)


def plot_activity_vs_flow(cfg, results, out_dir, written):
    """Activity in the measurement snail vs flow rate (v1 'activity_pump_ramp')."""
    import matplotlib.pyplot as plt

    const = [r for r in results if r.case.flow_source.kind == "constant"]
    if len(const) < 2:
        return None
    use_max = cfg.irradiation_scenario == "pulse"
    q = np.array([r.case.flow_source.rate for r in const]) / 1000.0
    order = np.argsort(q)
    fig, ax = plt.subplots(figsize=(9, 6))
    for n in const[0].nuclides:
        vals = np.array([r.meas(n).max() if use_max else r.meas(n)[-1] for r in const])
        ax.plot(q[order], vals[order], "o-", color=NUCLIDE_COLOR[n], label=NUCLIDES[n]["label"], markersize=7)
    ax.set_yscale("log")
    ax.set_xlabel("Flow rate [l/s]")
    ax.set_ylabel(("Peak" if use_max else "Final") + " activity [Bq]")
    ax.set_title("Measurement snail activity vs flow rate")
    ax.legend()
    return _save(fig, out_dir, "activity_vs_flow.png", written)


def plot_scenario(cfg, res, out_dir, written):
    """Reactor power and flow rate seen by one case, on the simulation grid."""
    import matplotlib.pyplot as plt

    c = res.case
    t0 = c.t - c.dt  # step start times
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True, gridspec_kw={"height_ratios": [1, 1]})
    ax1.step(t0, c.power_mw, where="post", color=SERIES[0])
    ax1.set_ylabel("Power [MW]")
    ax1.set_title(f"Irradiation and flow scenario: {c.label}")
    ax2.step(t0, c.flow / 1000.0, where="post", color=SERIES[0])
    ax2.set_ylabel("Flow rate [l/s]")
    ax2.set_xlabel("t [s]")
    ax2.set_xlim(0, c.t[-1])
    ax1.set_ylim(bottom=0)
    ax2.set_ylim(bottom=0)
    return _save(fig, out_dir, f"scenario_{c.label}.png", written)


def plot_pulse(cfg, res, out_dir, written):
    """Pulse recorder signal, moving average, and the per-step power used in the run."""
    import matplotlib.pyplot as plt

    ps = res.case.power_source
    raw = ps.raw
    t, sig, ma = raw["t"], raw["signal"], raw["ma"]
    tp = raw["peak_time"]
    win = (max(t[0], tp - 0.15), min(t[-1], tp + 0.35))
    m = (t >= win[0]) & (t <= win[1])
    scale = cfg.pulse_power_scale
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(t[m], sig[m] * scale, color="#b6d5f8", linewidth=1.0, label="Recorder signal (baseline removed)")
    ax.plot(t[m], ma[m] * scale, color=SERIES[0], label=f"Moving average ({cfg.MA2_TRIGA} samples)")
    c = res.case
    t0 = c.t - c.dt
    mm = (t0 >= win[0] - c.dt) & (t0 <= win[1])
    ax.step(t0[mm], c.power_mw[mm], where="post", color=SERIES[1], label=f"Per-step mean, dt = {c.dt * 1000:.3g} ms")
    ax.set_xlim(*win)
    ax.set_xlabel("t [s]")
    ax.set_ylabel(f"Power [MW]  (signal × {scale:g})")
    ax.set_title(
        f"TRIGA pulse {ps.pulse_id}: peak {raw['peak_signal'] * scale:.4g} MW, energy {raw['energy_mws']:.4g} MJ"
    )
    ax.legend(loc="upper right")
    return _save(fig, out_dir, f"pulse_{ps.pulse_id}_{c.label}.png", written)


def plot_measurement(cfg, results, measurement, out_dir, written):
    """Model vs measurement on one activity axis; the measurement is divided by the fitted factor k."""
    import matplotlib.pyplot as plt

    from .outputs import uncertainty

    res = results[cfg.measurement_case]
    n = measurement.nuclide
    a = res.meas(n)
    c = res.case
    k = measurement.fit_factor(c.t, a)
    show_power = np.ptp(c.power_mw) > 0
    nrows = 3 if show_power else 2
    ratios = [3, 1, 1] if show_power else [3, 1]
    fig, axes = plt.subplots(nrows, 1, figsize=(10, 8 if show_power else 7), sharex=True, gridspec_kw={"height_ratios": ratios})
    ax = axes[0]
    u = uncertainty(cfg, n)
    if u > 0:
        ax.fill_between(c.t, a * (1 - u), a * (1 + u), color=SERIES[0], alpha=0.18, linewidth=0, label=f"Model ±{u:.0%}")
    ax.plot(c.t, a, color=SERIES[0], label="KATANA computational tool")
    if k:
        ax.plot(measurement.t, measurement.as_activity(), "o", color=SERIES[1], markersize=4, alpha=0.85,
                label=f"{measurement.label}: (y - b) / k\nk = {k:.4g} per Bq, b = {measurement.background:.3g}")
    ax.set_ylabel(f"{NUCLIDES[n]['label']} activity [Bq]")
    ax.set_ylim(bottom=0)
    ax.set_title(f"Measurement snail {NUCLIDES[n]['label']}: model vs measurement ({c.label})")
    ax.legend(loc="upper right")
    t0 = c.t - c.dt
    axes[1].step(t0, c.flow / 1000.0, where="post", color=SERIES[0])
    axes[1].set_ylabel("Flow [l/s]")
    axes[1].set_ylim(bottom=0)
    if show_power:
        axes[2].step(t0, c.power_mw, where="post", color=SERIES[0])
        axes[2].set_ylabel("Power [MW]")
    axes[-1].set_xlabel("t [s]")
    tmax = min(c.t[-1], max(measurement.t.max(), c.t[0]))
    axes[-1].set_xlim(0, tmax)
    return _save(fig, out_dir, "measurement_comparison.png", written)


def make_all(cfg, results, out_dir, measurement=None):
    import matplotlib.pyplot as plt

    style()
    written = []
    for n in results[0].nuclides:
        plot_activity(cfg, results, n, out_dir, written)
        t_end = max(r.case.t[-1] for r in results)
        for a, b in cfg.plot_zoom or []:
            if a >= t_end or (a <= 0 and b >= t_end):
                continue  # outside the run, or identical to the full plot
            tag = "end" if math.isinf(b) else f"{b:g}"
            plot_activity(cfg, results, n, out_dir, written, xlim=(a, min(b, t_end)), suffix=f"_zoom_{a:g}-{tag}s")
    plot_activity_vs_flow(cfg, results, out_dir, written)
    for res in results:
        plot_scenario(cfg, res, out_dir, written)
    done_pulses = set()
    for res in results:
        ps = res.case.power_source
        if ps.kind == "pulse" and (ps.pulse_id, res.case.dt) not in done_pulses:
            done_pulses.add((ps.pulse_id, res.case.dt))
            plot_pulse(cfg, res, out_dir, written)
    if measurement is not None:
        plot_measurement(cfg, results, measurement, out_dir, written)
    if not cfg.show_plots:
        plt.close("all")
    return written
