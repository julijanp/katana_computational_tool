"""Run a full KATANA simulation from a validated configuration."""

from __future__ import annotations

import os
import shutil
import time
import warnings

from .config import describe, resolve_path
from .engine import simulate
from .geometry import SNAIL_COLS, LoopGeometry
from .nuclear import load_reaction_rates
from .scenarios import build_cases


class RunResult:
    def __init__(self, cfg, geometry, results, measurement, out_dir, files, summary, warnings_list):
        self.cfg = cfg
        self.geometry = geometry
        self.results = results
        self.measurement = measurement
        self.out_dir = out_dir
        self.files = files
        self.summary = summary
        self.warnings = warnings_list


def run(cfg, log=print, make_plots=None, pre_warnings=()):
    """Simulate every case in ``cfg`` and write all outputs. Returns RunResult."""
    from . import outputs

    t_start = time.perf_counter()
    caught = []
    with warnings.catch_warnings(record=True) as wlist:
        warnings.simplefilter("always")

        out_dir = resolve_path(cfg, cfg.output_dir)
        os.makedirs(out_dir, exist_ok=True)
        log(describe(cfg))

        geometry = LoopGeometry(cfg.n_voxels_pipe1, cfg.n_voxels_pipe2, cfg.n_voxels_pump)
        rr = load_reaction_rates(resolve_path(cfg, cfg.rr_file), cfg.nuclides, SNAIL_COLS)
        cases = build_cases(cfg)
        if cfg.gif and not 0 <= cfg.gif_case < len(cases):
            raise ValueError(f"'gif_case' = {cfg.gif_case} but there are only {len(cases)} cases (0..{len(cases) - 1}).")
        if cfg.plot_3d and cfg.plot_3d_case != "all" and not 0 <= cfg.plot_3d_case < len(cases):
            raise ValueError(f"'plot_3d_case' = {cfg.plot_3d_case} but there are only {len(cases)} cases.")
        if cfg.measurement_file and not 0 <= cfg.measurement_case < len(cases):
            raise ValueError(f"'measurement_case' = {cfg.measurement_case} but there are only {len(cases)} cases.")

        results = []
        for case in cases:
            fsteps, fnucs = None, None
            if cfg.gif and case.index == cfg.gif_case:
                from .animation import frame_steps

                fsteps, fnucs = frame_steps(cfg, case.n_steps), [cfg.gif_nuclide]
            res = simulate(
                case,
                geometry,
                rr,
                cfg.nuclides,
                cfg.voxel_volume,
                legacy_v1_numerics=cfg.legacy_v1_numerics,
                initial_state=cfg.initial_state,
                frame_steps=fsteps,
                frame_nuclides=fnucs,
            )
            results.append(res)
            peaks = ", ".join(f"{n} max {res.activity_meas[i].max():.4g} Bq" for i, n in enumerate(res.nuclides))
            log(f"  case {case.index} {case.label:<20} dt={case.dt:.4g} s  steps={case.n_steps}  "
                f"({res.runtime_s:.2f} s)  {peaks}")

        measurement = None
        if cfg.measurement_file:
            measurement = outputs.Measurement(cfg)
            r = results[cfg.measurement_case]
            k = measurement.fit_factor(r.case.t, r.meas(measurement.nuclide))
            if k:
                log(f"  measurement = k*A({measurement.nuclide}) + b: k = {k:.5g} per Bq, b = {measurement.background:.4g}")

        files, summary = outputs.write_tables(cfg, results, geometry, out_dir, measurement, log=log)

        if make_plots is None:
            make_plots = cfg.save_plots
        if make_plots:
            import matplotlib

            if not cfg.show_plots:
                matplotlib.use("Agg", force=True)
            from . import plotting

            files += plotting.make_all(cfg, results, out_dir, measurement)
            if cfg.gif:
                from .animation import make_gif

                files.append(make_gif(cfg, results[cfg.gif_case], geometry, out_dir, measurement, log=log,
                                      all_results=results))

            if cfg.plot_3d:
                from . import plot3d

                sel = range(len(results)) if cfg.plot_3d_case == "all" else [cfg.plot_3d_case]
                for i in sel:
                    r = results[i]
                    step = plot3d.snapshot_step(cfg, r, cfg.plot_3d_nuclide)
                    snap = simulate(  # cheap re-run that stores the whole loop at that step
                        r.case, geometry, rr, cfg.nuclides, cfg.voxel_volume,
                        legacy_v1_numerics=cfg.legacy_v1_numerics, initial_state=cfg.initial_state,
                        frame_steps=[step], frame_nuclides=[cfg.plot_3d_nuclide],
                    )
                    plot3d.plot_snail_bars(cfg, snap, geometry, step, out_dir, files)
                plot3d.plot_activity_surface(cfg, results, out_dir, files)

        if cfg.get("_config_file"):
            dst = os.path.join(out_dir, "config_used.txt")
            shutil.copyfile(cfg["_config_file"], dst)
            files.append(dst)
        caught = list(pre_warnings) + [str(w.message) for w in wlist]

    files.append(outputs.write_run_info(cfg, results, geometry, out_dir, caught, measurement, files))
    for w in caught:
        log(f"  ! {w}")
    log(f"Simulation completed in {time.perf_counter() - t_start:.1f} s. Results in: {out_dir}")

    if make_plots and cfg.show_plots:
        import matplotlib.pyplot as plt

        plt.show()
    return RunResult(cfg, geometry, results, measurement, out_dir, files, summary, caught)
