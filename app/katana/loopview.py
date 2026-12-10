"""Animated 2D view of the KATANA loop (issue #5).

Writes ``loop_<case>.html``, a self-contained page that draws the loop as in the
experiment: TRIGA core, radial piercing port (RPP), inner irradiation snail,
pipe 1, outer measurement snail, pump and return line. Every model voxel is one
cell, drawn where it sits in the flow path and coloured by its activity; a time
slider / play button steps through the run.

The snails are drawn as the model sees them: 6 passes x 22 voxels, column 0 on
the core side, with 180-degree turns at alternating ends. The layout is
schematic (not to scale); voxel counts and order are the model's.
"""

from __future__ import annotations

import base64
import json
import math
import os

import numpy as np

from .geometry import SNAIL_COLS, SNAIL_ROWS

_HERE = os.path.dirname(os.path.abspath(__file__))

# virtual drawing area (scaled to the window)
W, H = 1220, 620
CELL_W, CELL_H, ROW_PITCH = 10.0, 13.0, 18.0
IRR_X0, IRR_Y0 = 150.0, 120.0
MEAS_X0, MEAS_Y0 = 890.0, 340.0
LANE_TOP, LANE_BOT = 92.0, 246.0
RPP_X1 = 830.0
PUMP_X0, PUMP_Y0, PUMP_W, PUMP_H = 990.0, 505.0, 168.0, 70.0
RIGHT_X = 1190.0


def _snail_cells(order, x0, y0):
    """Ring-ordered (row, col) -> [x, y, w, h] cells."""
    return [[x0 + c * CELL_W + 0.6, y0 + r * ROW_PITCH, CELL_W - 1.2, CELL_H] for r, c in order]


def _row_mid(y0, r):
    return y0 + r * ROW_PITCH + CELL_H / 2


def _turns(x0, y0, first_turn_left):
    """U-turn connectors between consecutive passes (drawn grey, they are not model voxels)."""
    out = []
    for r in range(SNAIL_ROWS - 1):
        left = (r % 2 == 0) == first_turn_left
        x = x0 if left else x0 + SNAIL_COLS * CELL_W
        bulge = -9 if left else 9
        ya, yb = _row_mid(y0, r), _row_mid(y0, r + 1)
        n = 10
        out.append([[x + bulge * math.sin(math.pi * k / n), ya + (yb - ya) * k / n] for k in range(n + 1)])
    return out


def _split_polyline(path, n):
    """Split a polyline into n pieces of equal length -> list of polylines."""
    p = np.asarray(path, float)
    seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
    cum = np.concatenate(([0.0], np.cumsum(seg)))
    total = cum[-1]
    pieces = []
    for i in range(n):
        a, b = total * i / n, total * (i + 1) / n
        pts = [np.interp(a, cum, p[:, 0]), np.interp(a, cum, p[:, 1])]
        poly = [pts]
        for k in range(1, len(cum) - 1):
            if a < cum[k] < b:
                poly.append(p[k].tolist())
        poly.append([np.interp(b, cum, p[:, 0]), np.interp(b, cum, p[:, 1])])
        pieces.append([[round(float(x), 2), round(float(y), 2)] for x, y in poly])
    return pieces


def build_layout(geometry):
    g = geometry
    items = [None] * g.size
    for k, cell in enumerate(_snail_cells(g.irr_order, IRR_X0, IRR_Y0)):
        items[g.irr.start + k] = {"r": cell, "s": "Irradiation snail", "rc": g.irr_order[k].tolist()}
    for k, cell in enumerate(_snail_cells(g.meas_order, MEAS_X0, MEAS_Y0)):
        items[g.meas.start + k] = {"r": cell, "s": "Measurement snail", "rc": g.meas_order[k].tolist()}

    irr_right = IRR_X0 + SNAIL_COLS * CELL_W
    irr_in = (irr_right, _row_mid(IRR_Y0, 0))                    # [0, 21]
    irr_out = (irr_right, _row_mid(IRR_Y0, SNAIL_ROWS - 1))      # [5, 21]
    meas_in = (MEAS_X0, _row_mid(MEAS_Y0, 0))                    # [0, 0]
    meas_out = (MEAS_X0, _row_mid(MEAS_Y0, SNAIL_ROWS - 1))      # [5, 0]
    pump_mid_y = PUMP_Y0 + PUMP_H / 2

    pipe1 = [irr_out, (irr_right + 18, irr_out[1]), (irr_right + 18, LANE_BOT), (MEAS_X0 - 30, LANE_BOT),
             (MEAS_X0 - 30, meas_in[1]), meas_in]
    ret_a = [meas_out, (MEAS_X0 - 30, meas_out[1]), (MEAS_X0 - 30, pump_mid_y), (PUMP_X0, pump_mid_y)]
    ret_b = [(PUMP_X0 + PUMP_W, pump_mid_y), (RIGHT_X, pump_mid_y), (RIGHT_X, LANE_TOP), (irr_right + 18, LANE_TOP),
             (irr_right + 18, irr_in[1]), irr_in]

    n_ret, n_pump = g.n_return, min(g.n_pump, g.n_return)
    n_a = (n_ret - n_pump) * 3 // 10
    n_b = n_ret - n_pump - n_a
    for k, poly in enumerate(_split_polyline(pipe1, g.n_pipe1)):
        items[g.pipe1.start + k] = {"p": poly, "s": "Pipe 1", "k": k}
    r0 = g.ret.start
    if n_a:
        for k, poly in enumerate(_split_polyline(ret_a, n_a)):
            items[r0 + k] = {"p": poly, "s": "Return line (to pump)", "k": k}
    # pump: cells filled in a serpentine, flow from left to right
    if n_pump:
        cols = max(1, int(round(math.sqrt(n_pump * PUMP_W / PUMP_H))))
        rows = int(math.ceil(n_pump / cols))
        cw, ch = PUMP_W / cols, PUMP_H / rows
        for k in range(n_pump):
            c, rr = k // rows, k % rows
            if c % 2:
                rr = rows - 1 - rr
            items[r0 + n_a + k] = {"r": [PUMP_X0 + c * cw + 0.4, PUMP_Y0 + rr * ch + 0.4, cw - 0.8, ch - 0.8],
                                   "s": "Pump", "k": k}
    if n_b:
        for k, poly in enumerate(_split_polyline(ret_b, n_b)):
            items[r0 + n_a + n_pump + k] = {"p": poly, "s": "Return line (to irradiation snail)", "k": k}
    assert all(it is not None for it in items), "every ring voxel must be drawn"

    snail_w, snail_h = SNAIL_COLS * CELL_W, (SNAIL_ROWS - 1) * ROW_PITCH + CELL_H
    return {
        "W": W, "H": H,
        "items": items,
        "pipe_width": 6.0,
        "turns": _turns(IRR_X0, IRR_Y0, first_turn_left=True) + _turns(MEAS_X0, MEAS_Y0, first_turn_left=False),
        "core": {"cx": 70.0, "cy": IRR_Y0 + snail_h / 2, "r": 58.0},
        "rpp": [IRR_X0 - 14, LANE_TOP - 16, RPP_X1 - IRR_X0 + 14, LANE_BOT - LANE_TOP + 32],
        "boxes": [
            [IRR_X0 - 4, IRR_Y0 - 4, snail_w + 8, snail_h + 8],
            [MEAS_X0 - 4, MEAS_Y0 - 4, snail_w + 8, snail_h + 8],
            [PUMP_X0 - 3, PUMP_Y0 - 3, PUMP_W + 6, PUMP_H + 6],
        ],
        "detector": [MEAS_X0 + snail_w / 2, MEAS_Y0 + snail_h + 22],
        "arrows": [
            {"pos": [(irr_right + MEAS_X0) / 2 - 60, LANE_BOT], "dir": [1, 0]},
            {"pos": [(irr_right + MEAS_X0) / 2 + 60, LANE_TOP], "dir": [-1, 0]},
            {"pos": [RIGHT_X, (pump_mid_y + LANE_TOP) / 2], "dir": [0, -1]},
            {"pos": [MEAS_X0 - 30, (meas_out[1] + pump_mid_y) / 2], "dir": [0, 1]},
        ],
        "labels": [
            {"text": "TRIGA core", "x": 70.0, "y": IRR_Y0 + snail_h / 2 + 76, "align": "center"},
            {"text": "Radial piercing port (RPP)", "x": (IRR_X0 + RPP_X1) / 2 + 40, "y": LANE_TOP - 22, "align": "center"},
            {"text": "Irradiation snail", "x": IRR_X0 + snail_w / 2, "y": IRR_Y0 - 12, "align": "center", "bold": True},
            {"text": "core side", "x": IRR_X0, "y": IRR_Y0 + snail_h + 18, "align": "left", "small": True},
            {"text": "Pipe 1", "x": (irr_right + MEAS_X0) / 2, "y": LANE_BOT + 22, "align": "center"},
            {"text": "Return line", "x": (irr_right + MEAS_X0) / 2, "y": LANE_TOP + 22, "align": "center"},
            {"text": "Measurement snail", "x": MEAS_X0 + snail_w / 2, "y": MEAS_Y0 - 12, "align": "center", "bold": True},
            {"text": "Pump", "x": PUMP_X0 + PUMP_W / 2, "y": PUMP_Y0 + PUMP_H + 20, "align": "center", "bold": True},
        ],
        "note": "Schematic, not to scale. Each cell is one model voxel; snails: 6 passes x 22 voxels, "
                "column 0 on the core side, turns at alternating ends.",
    }


def even_steps(n_steps, max_frames):
    if n_steps <= max_frames:
        return np.arange(n_steps)
    return np.unique(np.linspace(0, n_steps - 1, max_frames).round().astype(int))


def _quantise(frames, decades):
    """Bq per voxel -> uint8 on a log scale (0 = below the range)."""
    vmax = float(frames.max())
    if vmax <= 0:
        return np.zeros(frames.shape, np.uint8), 0.0, 1.0
    lmax = math.log10(vmax)
    lmin = lmax - decades
    with np.errstate(divide="ignore", invalid="ignore"):
        lg = np.log10(np.where(frames > 0, frames, np.nan))
        q = np.round(1 + 254 * (lg - lmin) / (lmax - lmin))
    q = np.where(np.isnan(lg) | (lg < lmin), 0, np.clip(q, 1, 255))
    return q.astype(np.uint8), lmin, lmax


def write_loop_html(cfg, res, geometry, steps, out_dir, initial_step=0):
    """res must hold frames (all of res.frame_nuclides) at ``steps``."""
    from . import __version__
    from .plotting import case_legend

    c = res.case
    nuc_data = []
    for n in res.frame_nuclides:
        fr = np.stack([res.frame(s, n) for s in steps])          # (F, ring) Bq per voxel
        q, lmin, lmax = _quantise(fr, cfg.loop_view_decades)
        nuc_data.append({"key": n, "html": f"<sup>{n[1:]}</sup>{n[0]}", "lmin": lmin, "lmax": lmax,
                         "frames_b64": base64.b64encode(q.tobytes()).decode("ascii")})
    idx = even_steps(c.n_steps, 1500)
    data = {
        "version": __version__,
        "title": f"KATANA loop: {case_legend(res)}",
        "case": c.label,
        "layout": build_layout(geometry),
        "ring_size": geometry.size,
        "n_frames": int(len(steps)),
        "frame_t": np.round(c.t[steps], 4).tolist(),
        "frame_flow": np.round(c.flow[steps] / 1000.0, 5).tolist(),
        "frame_power": np.round(c.power_mw[steps], 6).tolist(),
        "frame_meas": {n: np.round(res.meas(n)[steps], 3).tolist() for n in res.frame_nuclides},
        "start_frame": int(np.argmin(np.abs(steps - initial_step))),
        "nuclides": nuc_data,
        "default_nuclide": cfg.loop_view_nuclide if cfg.loop_view_nuclide in res.frame_nuclides else res.frame_nuclides[0],
        "series": {
            "t": np.round(c.t[idx], 4).tolist(),
            "flow": np.round(c.flow[idx] / 1000.0, 5).tolist(),
            "power": np.round(c.power_mw[idx], 6).tolist(),
            "meas": {n: np.round(res.meas(n)[idx], 4).tolist() for n in res.frame_nuclides},
        },
        "voxel_volume": cfg.voxel_volume,
    }
    with open(os.path.join(_HERE, "templates", "loop_view.html"), "r", encoding="utf-8") as f:
        html = f.read()
    payload = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    html = html.replace("__KATANA_DATA__", payload).replace("__TITLE__", data["title"])
    path = os.path.join(out_dir, f"loop_{c.label}.html")
    with open(path, "w", encoding="utf-8") as f:
        f.write(html)
    return path
