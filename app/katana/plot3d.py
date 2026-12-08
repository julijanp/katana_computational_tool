"""3D result plots (issue #5), static part.

* ``activity_surface_<nuclide>.png`` - measurement-snail activity as a surface
  over time and flow rate (needs three or more constant flow rates).

The animated view of the loop is written by ``loopview.py``.
"""

from __future__ import annotations

import os

import numpy as np

from .nuclear import NUCLIDES
from .plotting import SEQ_BLUE, style


def _cmap():
    from matplotlib import colors

    return colors.LinearSegmentedColormap.from_list("katana_blue", SEQ_BLUE)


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
