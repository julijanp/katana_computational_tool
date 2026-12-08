"""Animated GIF: measurement-snail activity map, reactor power and activity curve."""

from __future__ import annotations

import math
import os

import numpy as np

from .nuclear import NUCLIDES
from .plotting import SEQ_BLUE, SERIES, TEXT, case_legend, style


def frame_steps(cfg, n_steps):
    """Step indices to render: every ``gif_stride``-th step, at most ``gif_max_frames``."""
    stride = cfg.gif_stride
    if stride == "auto":
        stride = max(1, int(math.ceil(n_steps / cfg.gif_max_frames)))
    steps = np.arange(stride - 1, n_steps, stride)
    if len(steps) > cfg.gif_max_frames:
        steps = steps[np.linspace(0, len(steps) - 1, cfg.gif_max_frames).astype(int)]
    return steps


def make_gif(cfg, res, geometry, out_dir, measurement=None, log=print):
    """Render the GIF. The static parts are drawn once; each frame redraws only the moving artists."""
    import matplotlib.pyplot as plt
    from matplotlib import colors
    from PIL import Image

    style()
    n = cfg.gif_nuclide
    c = res.case
    steps = res.frame_steps
    grids = geometry.meas_to_grid(res.frames[:, res.frame_nuclides.index(n), :])  # (F, 6, 22) Bq per voxel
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

    fig = plt.figure(figsize=(10, 8.5), dpi=90)
    gs = fig.add_gridspec(3, 1, height_ratios=[1.25, 0.55, 1.0], hspace=0.45)
    ax_map = fig.add_subplot(gs[0])
    ax_pow = fig.add_subplot(gs[1])
    ax_cur = fig.add_subplot(gs[2], sharex=ax_pow)

    # activity map
    im = ax_map.imshow(grids[0], cmap=cmap, norm=norm, aspect="auto", interpolation="nearest", animated=True)
    ax_map.grid(False)
    ax_map.set_xticks(range(0, grids.shape[2], 3))
    ax_map.set_yticks(range(grids.shape[1]))
    ax_map.set_xlabel("Column index (flow serpentine)")
    ax_map.set_ylabel("Row index")
    fig.colorbar(im, ax=ax_map, pad=0.02).set_label(f"{NUCLIDES[n]['label']} per voxel [Bq]")
    title = ax_map.text(0.0, 1.04, "", transform=ax_map.transAxes, fontsize=14, color=TEXT, animated=True)

    # power trace
    ax_pow.step(t_start, c.power_mw, where="post", color=SERIES[0], linewidth=1.5)
    ax_pow.set_ylabel("Power [MW]")
    ax_pow.set_ylim(0, max(float(np.max(c.power_mw)), 1e-12) * 1.15)
    ax_pow.tick_params(labelbottom=False)
    pow_line = ax_pow.axvline(times[0], color=TEXT, linestyle="--", linewidth=1.2, animated=True)
    pow_text = ax_pow.text(1.0, 1.04, "", transform=ax_pow.transAxes, ha="right", va="bottom", fontsize=11,
                           color=TEXT, animated=True)

    # activity curve
    ax_cur.plot(c.t, a, color=SERIES[0], label="KATANA computational tool")
    k = None
    if measurement is not None and measurement.nuclide == n and c.index == cfg.measurement_case:
        k = measurement.factor or measurement.fit_factor(c.t, a)
    scat = None
    if k:
        meas_activity = measurement.as_activity()
        scat = ax_cur.plot([], [], "o", color=SERIES[1], markersize=4, label=f"{measurement.label} (scaled)", animated=True)[0]
    cur_line = ax_cur.axvline(times[0], color=TEXT, linestyle="--", linewidth=1.2, animated=True)
    ax_cur.set_xlim(0, c.t[-1])
    ax_cur.set_ylim(0, max(float(a.max()), 1e-30) * 1.1)
    ax_cur.set_xlabel("t [s]")
    ax_cur.set_ylabel(f"{NUCLIDES[n]['label']} activity [Bq]")
    ax_cur.set_title(f"Measurement snail, {case_legend(res)}", fontsize=12)
    ax_cur.legend(loc="upper right")

    animated = [im, title, pow_line, pow_text, cur_line] + ([scat] if scat is not None else [])
    fig.canvas.draw()
    background = fig.canvas.copy_from_bbox(fig.bbox)

    frames = []
    for i in range(len(steps)):
        t = times[i]
        im.set_data(grids[i])
        title.set_text(f"Measurement snail: {NUCLIDES[n]['label']} @ t = {t:6.2f} s")
        pow_line.set_xdata([t, t])
        pow_text.set_text(f"P = {c.power_mw[steps[i]]:.3g} MW")
        cur_line.set_xdata([t, t])
        if scat is not None:
            m = measurement.t <= t
            scat.set_data(measurement.t[m], meas_activity[m])
        fig.canvas.restore_region(background)
        for art in animated:
            art.axes.draw_artist(art) if art.axes is not None else fig.draw_artist(art)
        rgba = np.asarray(fig.canvas.buffer_rgba())
        frames.append(Image.fromarray(rgba[..., :3].copy()).quantize(colors=128))
    plt.close(fig)

    path = os.path.join(out_dir, f"activity_{n}_{c.label}.gif")
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=int(1000 / cfg.gif_fps), loop=0, optimize=False)
    log(f"  GIF saved: {path} ({len(frames)} frames)")
    return path
