"""3D result plots (issue #5).

* ``snail3d_<nuclide>_<case>_t<time>s.png`` - voxel activity of the irradiation
  and the measurement snail at one instant, as 3D bars on the 6 x 22 voxel grid
  (row = winding layer, column = position along the serpentine).
* ``activity_surface_<nuclide>.png`` - measurement-snail activity as a surface
  over time and flow rate (needs three or more constant flow rates).
"""

from __future__ import annotations

import os

import numpy as np

from .nuclear import NUCLIDES
from .plotting import SEQ_BLUE, TEXT2, case_legend, style


def _cmap():
    from matplotlib import colors

    return colors.LinearSegmentedColormap.from_list("katana_blue", SEQ_BLUE)


def snapshot_step(cfg, res, nuclide):
    """Step index for the 3D snapshot: peak of the measurement-snail activity, or the given time."""
    if cfg.plot_3d_time == "peak":
        return int(np.argmax(res.meas(nuclide)))
    return int(np.clip(np.argmin(np.abs(res.case.t - cfg.plot_3d_time)), 0, res.case.n_steps - 1))


def plot_snail_bars(cfg, res, geometry, step, out_dir, written):
    """3D bar chart of both snails' voxel activities at ``step`` (frame must be stored)."""
    import matplotlib.pyplot as plt
    from matplotlib import colors

    style()
    n = cfg.plot_3d_nuclide
    c = res.case
    ring = res.frame(step, n)
    grids = [("Irradiation snail", geometry.irr_to_grid(ring)), ("Measurement snail", geometry.meas_to_grid(ring))]
    cmap = _cmap()

    fig = plt.figure(figsize=(15, 6.5))
    rows, cols = grids[0][1].shape
    xx, yy = np.meshgrid(np.arange(cols), np.arange(rows))
    x, y = xx.ravel() - 0.4, yy.ravel() - 0.35
    for i, (name, g) in enumerate(grids):
        ax = fig.add_subplot(1, 2, i + 1, projection="3d")
        z = g.ravel()
        top = float(z.max()) if z.max() > 0 else 1.0
        norm = colors.Normalize(vmin=0, vmax=top)
        ax.bar3d(x, y, np.zeros_like(z), 0.8, 0.7, z, color=cmap(norm(z)), shade=True, edgecolor="none")
        ax.set_xlabel("Column index", labelpad=8)
        ax.set_ylabel("Row (layer)", labelpad=6)
        ax.set_zlabel(f"{NUCLIDES[n]['label']} per voxel [Bq]", labelpad=10)
        ax.set_xticks(range(0, cols, 3))
        ax.set_yticks(range(rows))
        ax.set_xlim(-0.5, cols - 0.5)
        ax.set_ylim(-0.5, rows - 0.5)
        ax.set_zlim(0, top * 1.05)
        ax.view_init(elev=28, azim=-58)
        total = float(z.sum())
        ax.set_title(f"{name}: total {total:.4g} Bq", fontsize=13)
        for pane in (ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane):
            pane.set_alpha(0.0)
    pump = "pump on" if c.flow[step] > 0 else "pump off"
    fig.suptitle(
        f"{NUCLIDES[n]['label']} voxel activity at t = {c.t[step]:.2f} s  ({case_legend(res)}, "
        f"P = {c.power_mw[step]:.3g} MW, {pump})",
        fontsize=14,
    )
    fig.text(0.5, 0.02, "Separate vertical scales: activity decays between the two snails.", ha="center",
             fontsize=10, color=TEXT2)
    p = os.path.join(out_dir, f"snail3d_{n}_{c.label}_t{c.t[step]:.1f}s.png")
    fig.savefig(p)
    plt.close(fig)
    written.append(p)
    return p


def plot_activity_surface(cfg, results, out_dir, written):
    """Measurement-snail activity over time and flow rate (constant-flow cases only)."""
    import matplotlib.pyplot as plt
    from matplotlib import colors

    const = [r for r in results if r.case.flow_source.kind == "constant"]
    q_values = sorted(set(r.case.flow_source.rate for r in const))
    if len(q_values) < 3:
        return None
    style()
    n = cfg.plot_3d_nuclide
    by_q = {}
    for r in const:
        by_q.setdefault(r.case.flow_source.rate, r)  # first case per flow rate
    t_end = min(by_q[q].case.t[-1] for q in q_values)
    t = np.linspace(0, t_end, 400)
    q = np.array(q_values)
    A = np.array([np.interp(t, by_q[v].case.t, by_q[v].meas(n), left=0.0) for v in q_values])
    T, Q = np.meshgrid(t, q / 1000.0)

    fig = plt.figure(figsize=(11, 7.5))
    ax = fig.add_subplot(projection="3d")
    norm = colors.Normalize(vmin=0, vmax=float(A.max()) if A.max() > 0 else 1.0)
    ax.plot_surface(T, Q, A, facecolors=_cmap()(norm(A)), rstride=1, cstride=2, linewidth=0, antialiased=True,
                    shade=False)
    for v, row in zip(q / 1000.0, A):  # outline each simulated flow rate
        ax.plot(t, np.full_like(t, v), row, color="#0e3d7e", linewidth=0.8)
    ax.set_xlabel("t [s]", labelpad=8)
    ax.set_ylabel("Flow rate [l/s]", labelpad=8)
    ax.set_zlabel(f"{NUCLIDES[n]['label']} activity [Bq]", labelpad=10)
    ax.view_init(elev=30, azim=-62)
    for pane in (ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane):
        pane.set_alpha(0.0)
    ax.set_title(f"Measurement snail {NUCLIDES[n]['label']} activity vs time and flow rate "
                 f"({len(q_values)} flow rates)", fontsize=13)
    p = os.path.join(out_dir, f"activity_surface_{n}.png")
    fig.savefig(p)
    plt.close(fig)
    written.append(p)
    return p
