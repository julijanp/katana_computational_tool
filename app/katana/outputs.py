"""Result files: time series (CSV), summary (CSV), Excel workbook, run record."""

from __future__ import annotations

import datetime
import hashlib
import os
import platform
import sys

import numpy as np

from . import __version__
from .config import describe, resolve_path
from .scenarios import read_xy


# --------------------------------------------------------------------------
# Measurement overlay
# --------------------------------------------------------------------------
class Measurement:
    """Measured detector signal (e.g. 3He count rate) for comparison with the model."""

    def __init__(self, cfg):
        path = resolve_path(cfg, cfg.measurement_file)
        t, y = read_xy(path, cfg.measurement_time_column, cfg.measurement_value_column, what="measurement")
        t = t - cfg.measurement_time_offset
        keep = t >= 0
        self.path = path
        self.t = t[keep]
        self.y = y[keep] * cfg.measurement_scale
        self.label = cfg.measurement_label
        self.nuclide = cfg.measurement_nuclide
        self.background_mode = cfg.measurement_background
        self.factor = None      # fitted k: measurement ~ k * activity + background
        self.background = 0.0

    def fit_factor(self, t_model, a_model):
        """Least squares: measured = k * modelled activity + background (fitted or fixed)."""
        inside = (self.t >= t_model[0]) & (self.t <= t_model[-1])
        if inside.sum() < 3:
            self.factor = None
            return None
        a = np.interp(self.t[inside], t_model, a_model)
        y = self.y[inside]
        if self.background_mode == "fit":
            design = np.column_stack([a, np.ones_like(a)])
            (k, b), *_ = np.linalg.lstsq(design, y, rcond=None)
        else:
            b = float(self.background_mode)
            den = float(np.dot(a, a))
            k = float(np.dot(a, y - b) / den) if den > 0 else 0.0
        self.factor = float(k) if k > 0 else None
        self.background = float(b)
        return self.factor

    def as_activity(self):
        """Measured signal converted to equivalent activity: (y - background) / k."""
        return (self.y - self.background) / self.factor


# --------------------------------------------------------------------------
# Tables
# --------------------------------------------------------------------------
def uncertainty(cfg, nuclide):
    return float(cfg.get(f"uncertainty_{nuclide}", 0.0) or 0.0)


def timeseries_frame(cfg, res):
    import pandas as pd

    c = res.case
    cols = {
        "time_s": c.t,
        "flow_cm3_s": c.flow,
        "voxels_moved": c.shifts,
        "power_MW": c.power_mw,
    }
    for i, n in enumerate(res.nuclides):
        cols[f"A_meas_{n}_Bq"] = res.activity_meas[i]
        u = uncertainty(cfg, n)
        if u > 0:
            cols[f"A_meas_{n}_lo_Bq"] = res.activity_meas[i] * (1 - u)
            cols[f"A_meas_{n}_hi_Bq"] = res.activity_meas[i] * (1 + u)
    for i, n in enumerate(res.nuclides):
        cols[f"A_irr_{n}_Bq"] = res.activity_irr[i]
    return pd.DataFrame(cols)


def _transit(n_voxels, voxel_volume, rate):
    return n_voxels * voxel_volume / rate if rate > 0 else float("nan")


def summary_frame(cfg, results, geometry, measurement=None):
    import pandas as pd

    rows = []
    for res in results:
        c = res.case
        fs, ps = c.flow_source, c.power_source
        row = {
            "case": c.label,
            "flow_cm3_s": fs.rate if fs.kind == "constant" else np.nan,
            "flow_source": fs.label,
            "power_source": ps.label,
            "pulse_id": ps.pulse_id or "",
            "dt_s": c.dt,
            "n_steps": c.n_steps,
            "simulated_time_s": c.n_steps * c.dt,
            "loop_transit_s": _transit(geometry.size, cfg.voxel_volume, fs.reference_rate),
            "irr_to_meas_transit_s": _transit(geometry.n_pipe1, cfg.voxel_volume, fs.reference_rate),
            "runtime_s": res.runtime_s,
        }
        for i, n in enumerate(res.nuclides):
            a = res.activity_meas[i]
            j = int(np.argmax(a))
            row[f"A_meas_{n}_max_Bq"] = a[j]
            row[f"t_max_{n}_s"] = c.t[j]
            row[f"A_meas_{n}_final_Bq"] = a[-1]
        if measurement is not None and c.index == cfg.measurement_case and measurement.factor is not None:
            row["measured_per_Bq"] = measurement.factor
            row["measured_background"] = measurement.background
        rows.append(row)
    return pd.DataFrame(rows)


def write_tables(cfg, results, geometry, out_dir, measurement=None, log=print):
    import pandas as pd

    written = []
    summary = summary_frame(cfg, results, geometry, measurement)
    p = os.path.join(out_dir, "summary.csv")
    summary.to_csv(p, index=False)
    written.append(p)

    series = {}
    for res in results:
        df = timeseries_frame(cfg, res)
        series[res.case.label] = df
        if cfg.save_timeseries:
            p = os.path.join(out_dir, f"timeseries_{res.case.label}.csv")
            df.to_csv(p, index=False, float_format="%.8g")
            written.append(p)

    if cfg.save_excel:
        p = os.path.join(out_dir, "KATANA_results.xlsx")
        max_rows = max(r.case.n_steps for r in results)
        if max_rows > 1_000_000:
            log(f"  ! Excel output skipped: {max_rows} rows exceed the sheet limit (CSV files are complete).")
        else:
            try:
                with pd.ExcelWriter(p) as xw:
                    summary.to_excel(xw, sheet_name="summary", index=False)
                    # one sheet per nuclide, time/activity column pair per case (as in v1 Activity_vs_Flow files)
                    for n in results[0].nuclides:
                        block = {}
                        for res in results:
                            lab = res.case.label
                            block[f"Time_(s)_{lab}"] = pd.Series(res.case.t)
                            block[f"Activity_(Bq)_{lab}"] = pd.Series(res.meas(n))
                        pd.DataFrame(block).to_excel(xw, sheet_name=f"activity_{n}", index=False)
                    for res in results:
                        sheet = f"scenario_{res.case.label}"[:31]
                        series[res.case.label][["time_s", "flow_cm3_s", "power_MW"]].to_excel(xw, sheet_name=sheet, index=False)
                written.append(p)
            except ImportError:
                log("  ! Excel output skipped: install 'openpyxl' to write .xlsx files.")
    return written, summary


# --------------------------------------------------------------------------
# Run record (provenance)
# --------------------------------------------------------------------------
def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def write_run_info(cfg, results, geometry, out_dir, warnings_list, measurement=None, written=()):
    import matplotlib
    import pandas as pd

    inputs = []
    if cfg.get("_config_file"):
        inputs.append(("config", cfg["_config_file"]))
    inputs.append(("reaction rates", resolve_path(cfg, cfg.rr_file)))
    seen = set()
    for res in results:
        for src in (res.case.power_source, res.case.flow_source):
            path = src.raw.get("path") if src.raw else None
            if path and path not in seen:
                seen.add(path)
                kind = {"pulse": "pulse record", "power_file": "power file", "file": "flow file"}.get(src.kind, src.kind)
                inputs.append((kind, path))
    if measurement is not None:
        inputs.append(("measurement", measurement.path))

    lines = [
        f"KATANA computational tool v{__version__}",
        f"Run finished : {datetime.datetime.now().isoformat(timespec='seconds')}",
        f"Command      : {' '.join(sys.argv)}",
        f"Python {platform.python_version()} | numpy {np.__version__} | pandas {pd.__version__} | "
        f"matplotlib {matplotlib.__version__} | {platform.platform()}",
        "",
        describe(cfg),
        "",
        "Input files (sha256):",
    ]
    for kind, path in inputs:
        lines.append(f"  {kind:<15} {sha256(path)}  {path}")
    lines += ["", "Loop volumes [l]:"]
    for k, v in geometry.volumes_l(cfg.voxel_volume).items():
        lines.append(f"  {k:<20} {v:8.3f}")
    lines += ["", "Cases:"]
    for res in results:
        c = res.case
        lines.append(
            f"  [{c.index}] {c.label:<22} dt = {c.dt:.6g} s, steps = {c.n_steps}, "
            f"t_end = {c.n_steps * c.dt:.4g} s, runtime = {res.runtime_s:.2f} s"
        )
        if c.flow_source.reference_rate > 0:
            lab = "at peak flow" if c.flow_source.kind == "file" else "at constant flow"
            lines.append(f"        transit times {lab} ({c.flow_source.reference_rate:g} cm3/s):")
            for k, v in geometry.transit_times(c.flow_source.reference_rate, cfg.voxel_volume).items():
                lines.append(f"          {k:<38} {v:9.3f} s")
        if measurement is not None and c.index == cfg.measurement_case and measurement.factor is not None:
            lines.append(
                f"        measurement = k * A({measurement.nuclide}) + b :  k = {measurement.factor:.6g} per Bq, "
                f"b = {measurement.background:.4g} ({'fitted' if measurement.background_mode == 'fit' else 'fixed'})"
            )
    if warnings_list:
        lines += ["", "Warnings:"] + [f"  - {w}" for w in warnings_list]
    lines += ["", "Output files:"] + [f"  {os.path.basename(p)}" for p in written]
    p = os.path.join(out_dir, "run_info.txt")
    with open(p, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return p
