"""Animated GIF: measurement-snail activity map, the driving scenario (pump flow
and/or reactor power) and the activity curve, for pump pulses and reactor pulses."""

from __future__ import annotations

import math
import os

import numpy as np

from .nuclear import NUCLIDES
from .plotting import SEQ_BLUE, SERIES, TEXT, case_color, case_legend, style


def frame_steps(cfg, n_steps):
    """Step indices to render: every ``gif_stride``-th step, at most ``gif_max_frames``."""
    stride = cfg.gif_stride
    if stride == "auto":
        stride = max(1, int(math.ceil(n_steps / cfg.gif_max_frames)))
    steps = np.arange(stride - 1, n_steps, stride)
    if len(steps) > cfg.gif_max_frames:
        steps = steps[np.linspace(0, len(steps) - 1, cfg.gif_max_frames).astype(int)]
    return steps


def driver_panels(case):
    """Which scenario traces to animate: flow when the pump changes, power when the reactor does.

    At least one is always shown (flow for a constant scenario)."""
    flow_varies = np.ptp(case.flow) > 0
    power_varies = np.ptp(case.power_mw) > 0
    panels = []
    if flow_varies or not power_varies:
        panels.append("flow")
    if power_varies:
        panels.append("power")
    return panels


def make_gif(cfg, res, geometry, out_dir, measurement=None, log=print, all_results=None):
    """Render the GIF. Static parts are drawn once; each frame redraws only the moving artists."""
    import matplotlib.pyplot as plt
    from matplotlib import colors
    from PIL import Image

    style()
    n = cfg.gif_nuclide
    c = res.case
    steps = frame_steps(cfg, c.n_steps)
    ring = np.stack([res.frame(s, n) for s in steps])          # (F, ring) Bq per voxel
    grids = geometry.meas_to_grid(ring)                        # (F, 6, 22)
    a = res.meas(n)
    times = c.t[steps]
    t_start = c.t - c.dt

    vmax = float(grids.max()) if grids.size and grids.max() > 0 else 1.0
    if cfg.gif_log_scale:
        vmin = vmax * 1e-3
        norm = colors.LogNorm(vmin=vmin, vmax=vmax)
        grids = np.clip(grids, vmin, None)
    else:
        norm = colors.Normalize(vmin=0, vmax=vmax)
    cmap = colors.LinearSegmentedColormap.from_list("katana_blue", SEQ_BLUE)

    panels = driver_panels(c)
    heights = [1.25] + [0.5] * len(panels) + [1.0]
    fig = plt.figure(figsize=(10, 7.2 + 1.3 * len(panels)), dpi=90)
    gs = fig.add_gridspec(len(heights), 1, height_ratios=heights, hspace=0.5)
    ax_map = fig.add_subplot(gs[0])
    ax_cur = fig.add_subplot(gs[-1])
    animated = []

    # activity map of the measurement snail
    im = ax_map.imshow(grids[0], cmap=cmap, norm=norm, aspect="auto", interpolation="nearest", animated=True)
    ax_map.grid(False)
    ax_map.set_xticks(range(0, grids.shape[2], 3))
    ax_map.set_yticks(range(grids.shape[1]))
    ax_map.set_xlabel("Column index (flow serpentine)")
    ax_map.set_ylabel("Row index")
    fig.colorbar(im, ax=ax_map, pad=0.02).set_label(f"{NUCLIDES[n]['label']} per voxel [Bq]")
    title = ax_map.text(0.0, 1.04, "", transform=ax_map.transAxes, fontsize=14, color=TEXT, animated=True)
    animated += [im, title]

    # scenario traces (pump flow / reactor power)
    readouts = []
    for i, kind in enumerate(panels):
        ax = fig.add_subplot(gs[1 + i], sharex=ax_cur)
        if kind == "flow":
            y, ylabel, fmt = c.flow / 1000.0, "Flow [l/s]", "Q = {:.3g} l/s"
        else:
            y, ylabel, fmt = c.power_mw, "Power [MW]", "P = {:.3g} MW"
        ax.step(t_start, y, where="post", color=SERIES[0], linewidth=1.5)
        ax.set_ylabel(ylabel)
        ax.set_ylim(0, max(float(np.max(y)), 1e-12) * 1.15)
        ax.tick_params(labelbottom=False)
        line = ax.axvline(times[0], color=TEXT, linestyle="--", linewidth=1.2, animated=True)
        text = ax.text(1.0, 1.04, "", transform=ax.transAxes, ha="right", va="bottom", fontsize=11, color=TEXT,
                       animated=True)
        readouts.append((line, text, y, fmt))
        animated += [line, text]

    # activity curves: the animated case, plus the other cases for comparison
    others = [r for r in (all_results or []) if r is not res]
    for r in others:
        ax_cur.plot(r.case.t, r.meas(n), color=case_color(r.case.index), linewidth=1.2, alpha=0.7,
                    label=case_legend(r))
    ax_cur.plot(c.t, a, color=case_color(c.index), linewidth=2.4,
                label=case_legend(res) if others else "KATANA computational tool")
    k = None
    if measurement is not None and measurement.nuclide == n and c.index == cfg.measurement_case:
        k = measurement.factor or measurement.fit_factor(c.t, a)
    scat = None
    if k:
        meas_activity = measurement.as_activity()
        scat = ax_cur.plot([], [], "o", color="#191919", markersize=3.5, alpha=0.8,
                           label=f"{measurement.label} (scaled)", animated=True)[0]
        animated.append(scat)
    cur_line = ax_cur.axvline(times[0], color=TEXT, linestyle="--", linewidth=1.2, animated=True)
    animated.append(cur_line)
    ax_cur.set_xlim(0, c.t[-1])
    top = max([float(a.max())] + [float(r.meas(n)[r.case.t <= c.t[-1]].max(initial=0)) for r in others])
    ax_cur.set_ylim(0, max(top, 1e-30) * 1.1)
    ax_cur.set_xlabel("t [s]")
    ax_cur.set_ylabel(f"{NUCLIDES[n]['label']} activity [Bq]")
    ax_cur.set_title(f"Measurement snail, {case_legend(res)}", fontsize=12)
    ax_cur.legend(loc="upper right", fontsize=10)

    fig.canvas.draw()
    background = fig.canvas.copy_from_bbox(fig.bbox)

    frames = []
    for i, s in enumerate(steps):
        t = times[i]
        im.set_data(grids[i])
        pump = "pump on" if c.flow[s] > 0 else "pump off"
        title.set_text(f"Measurement snail: {NUCLIDES[n]['label']} @ t = {t:6.2f} s   ({pump})")
        for line, text, y, fmt in readouts:
            line.set_xdata([t, t])
            text.set_text(fmt.format(y[s]))
        cur_line.set_xdata([t, t])
        if scat is not None:
            m = measurement.t <= t
            scat.set_data(measurement.t[m], meas_activity[m])
        fig.canvas.restore_region(background)
        for art in animated:
            art.axes.draw_artist(art)
        rgba = np.asarray(fig.canvas.buffer_rgba())
        frames.append(Image.fromarray(rgba[..., :3].copy()).quantize(colors=128))
    plt.close(fig)

    path = os.path.join(out_dir, f"activity_{n}_{c.label}.gif")
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=int(1000 / cfg.gif_fps), loop=0)
    log(f"  GIF saved: {path} ({len(frames)} frames)")
    return path
