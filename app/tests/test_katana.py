"""Tests for KATANA computational tool v2.0.

Run from the app folder:  python -m pytest tests -q
"""

import math
import os
import shutil
import sys
import warnings
from types import SimpleNamespace

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
APP = os.path.dirname(HERE)
sys.path.insert(0, APP)
sys.path.insert(0, HERE)

import v1_reference as v1  # noqa: E402
from katana.config import ConfigError, build_config, load_config, parse_intervals, read_config_file  # noqa: E402
from katana.engine import simulate  # noqa: E402
from katana.geometry import LoopGeometry  # noqa: E402
from katana.nuclear import NUCLIDES, decay_constant, load_reaction_rates  # noqa: E402
from katana.scenarios import build_cases, schedule_mask, shifts_from_flow, step_average  # noqa: E402

RR_FILE = os.path.join(APP, "WACT_RR.xlsx")
NUCS = ["N16", "N17", "O19"]
V = 21.65


@pytest.fixture(scope="module")
def rr():
    return load_reaction_rates(RR_FILE, NUCS, 22)


@pytest.fixture(scope="module")
def geom():
    return LoopGeometry(31, 49, 240)


def _v1_run(rr_row, lam, dt, on, power_mw, n1=31, n2=289):
    """Reference: v1 functions, pump on -> transport, off -> decay, then irradiation."""
    irr = np.zeros((6, 22))
    meas = np.zeros((6, 22))
    p1 = np.zeros((1, n1))
    p2 = np.zeros((1, n2))
    act = np.empty(len(on))
    snaps = {}
    for f in range(len(on)):
        if on[f]:
            irr, meas, p1, p2 = v1.transport(irr, meas, lam, dt, n1, n2, p1, p2)
        else:
            irr, meas, p1, p2 = v1.decay(irr, meas, lam, dt, n1, n2, p1, p2)
        irr = v1.irradiation(irr, rr_row, dt, lam, power_mw[f] / 0.25)  # v1 multiplies by 0.25
        act[f] = meas.sum() * V
        snaps[f] = (meas.copy(), irr.copy())
    return act, snaps


# --------------------------------------------------------------------------
# Engine
# --------------------------------------------------------------------------
def test_engine_reproduces_v1_exactly_in_legacy_mode(rr, geom):
    rng = np.random.default_rng(7)
    n = 2500
    dt = V / 500.0
    on = np.repeat(rng.random(n // 50) < 0.7, 50)
    power = np.abs(rng.normal(0.25, 0.1, n))
    case = SimpleNamespace(n_steps=n, dt=dt, power_mw=power, shifts=on.astype(int))
    check = np.array([100, 1234, 2499])
    res = simulate(case, geom, rr, NUCS, V, legacy_v1_numerics=True, frame_steps=check, frame_nuclides=NUCS)
    for o, nuc in enumerate(NUCS):
        ref, snaps = _v1_run(rr[o], decay_constant(nuc), dt, on, power)
        np.testing.assert_allclose(res.activity_meas[o], ref, rtol=1e-12, atol=1e-9 * ref.max())
        # voxel-level map (used by the GIF) has the same orientation as the v1 matrix
        meas_grids = geom.meas_to_grid(res.frames[:, o, :]) / V  # frames hold the whole ring
        irr_grids = geom.irr_to_grid(res.frames[:, o, :]) / V
        for i, f in enumerate(check):
            m_ref, i_ref = snaps[f]
            np.testing.assert_allclose(meas_grids[i], m_ref, rtol=1e-12, atol=1e-12 * m_ref.max())
            np.testing.assert_allclose(irr_grids[i], i_ref, rtol=1e-12, atol=1e-12 * i_ref.max())


def test_corrected_scheme_close_to_v1(rr, geom):
    n = 6000
    dt = V / 670.0
    on = np.ones(n, dtype=bool)
    power = np.full(n, 0.25)
    case = SimpleNamespace(n_steps=n, dt=dt, power_mw=power, shifts=on.astype(int))
    res = simulate(case, geom, rr, NUCS, V)
    for o, nuc in enumerate(NUCS):
        ref, _ = _v1_run(rr[o], decay_constant(nuc), dt, on, power)
        assert abs(res.activity_meas[o, -1] / ref[-1] - 1) < 2e-3


@pytest.mark.parametrize("q", [670.0, 200.0])
def test_recirculating_equilibrium_matches_closed_form(rr, geom, q):
    """Constant flow and power: every parcel repeats the same loop history (period L steps)."""
    dt = V / q
    n = 80 * geom.size  # O-19 needs ~40 half-lives to converge to 1e-9
    p_mw = 0.25
    case = SimpleNamespace(n_steps=n, dt=dt, power_mw=np.full(n, p_mw), shifts=np.ones(n, dtype=int))
    res = simulate(case, geom, rr, NUCS, V)
    L = geom.size
    for o, nuc in enumerate(NUCS):
        d = math.exp(-decay_constant(nuc) * dt)
        r = geom.irradiation_rates(rr)[o]
        s = sum(r[j] * (1 - d) * p_mw * d ** (131 - j) for j in range(132))
        v_out = s / (1 - d ** L)  # leaving the irradiation snail
        a_meas = V * sum(v_out * d ** (geom.n_pipe1 + 1 + m) for m in range(132))
        assert res.activity_meas[o, -1] == pytest.approx(a_meas, rel=1e-9)


def test_pump_off_decay_is_exponential(rr, geom):
    n = 500
    dt = 0.05
    case = SimpleNamespace(n_steps=n, dt=dt, power_mw=np.r_[0.25, np.zeros(n - 1)], shifts=np.zeros(n, dtype=int))
    res = simulate(case, geom, rr, NUCS, V, initial_state="saturated")
    for o, nuc in enumerate(NUCS):
        a0 = rr[o][geom.irr_columns].sum() * 0.25 * V
        # step 0 keeps saturation (decay balanced by production), then pure decay
        expected = a0 * np.exp(-decay_constant(nuc) * np.arange(n) * dt)
        np.testing.assert_allclose(res.activity_irr[o], expected, rtol=1e-10)
        assert np.all(res.activity_meas[o] == 0)


def test_multi_voxel_shift_closes_the_ring(rr, geom):
    """Activity made in one step travels the whole loop (4 voxels per step) and returns intact."""
    from katana import nuclear

    nuclear.NUCLIDES["X"] = {"half_life": 1e6, "rr_column": "N16RR", "reaction": "", "label": "X"}
    try:
        L = geom.size
        assert L % 4 == 0
        n = L // 4 + 5
        dt = 0.1
        case = SimpleNamespace(n_steps=n, dt=dt, power_mw=np.r_[1.0, np.zeros(n - 1)], shifts=np.full(n, 4))
        res = simulate(case, geom, rr[:1], ["X"], V)
        d = math.exp(-decay_constant("X") * dt)
        a0 = res.activity_irr[0, 0]
        assert a0 > 0 and res.activity_meas[0, 0] == 0
        assert np.all(res.activity_irr[0] + res.activity_meas[0] <= a0 * (1 + 1e-12))
        assert res.activity_meas[0].max() > 0.9 * a0          # slug passes the measurement snail
        assert res.activity_irr[0, L // 4] == pytest.approx(a0 * d ** (L // 4), rel=1e-12)  # back home
    finally:
        del nuclear.NUCLIDES["X"]


# --------------------------------------------------------------------------
# Scenarios
# --------------------------------------------------------------------------
def test_shifts_conserve_volume():
    rng = np.random.default_rng(3)
    flow = rng.uniform(0, 700, 1000)
    dt = 0.03
    s = shifts_from_flow(flow, dt, V)
    assert s.sum() == math.floor(flow.sum() * dt / V + 1e-9)
    assert np.all(s >= 0)
    # constant flow with auto time step -> exactly one voxel per step
    assert np.all(shifts_from_flow(np.full(9000, 670.0), V / 670.0, V) == 1)


def test_legacy_pump_steps_match_v1_semantics():
    dt, n = 0.04, 100
    on = schedule_mask([((5 + 1) * dt, 60 * dt)], dt, n)  # how legacy steps map to seconds
    f = np.arange(n)
    np.testing.assert_array_equal(on, (f > 5) & (f < 60))


def test_step_average_conserves_integral():
    freq = 20000.0
    t = np.arange(200000) / freq
    y = np.exp(-((t - 3.3) / 0.02) ** 2) * 100
    dt = V / 670.0
    n = int(math.ceil(t[-1] / dt)) + 5
    p = step_average(t, y, dt, n, outside="zero")
    assert p.sum() * dt == pytest.approx(np.trapezoid(y, t) if hasattr(np, "trapezoid") else np.trapz(y, t), rel=1e-9)
    # sparse samples: linear interpolation
    p2 = step_average(np.array([0.0, 10.0]), np.array([0.0, 10.0]), 1.0, 10)
    np.testing.assert_allclose(p2, np.arange(10) + 0.5)


# --------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------
def _write(tmp_path, text, name="config.txt"):
    p = tmp_path / name
    p.write_text(text)
    shutil.copy(RR_FILE, tmp_path / "WACT_RR.xlsx")
    return str(p)


def test_v1_config_files_still_load():
    for name in ("config.txt", "config_steady_sample.txt"):
        cfg = load_config(os.path.join(APP, name))
        assert cfg.irradiation_scenario == "steady"
        assert cfg.flow_rate_ramp == [670.0, 500.0, 200.0]
        assert cfg.pump_start == 0 and cfg.pump_stop == 15256


def test_config_parsing_features(tmp_path):
    (tmp_path / "pulse774.txt").write_text("0 0 0 0\n" * 10)
    p = _write(
        tmp_path,
        """
irradiation_scenario = Pulse     # case-insensitive, inline comment
Nmoves = 100
flow_rate_ramp = 670
ID_TRIGA = 774                   # single value (crashed v1)
fig = 1                          # README alias for gif
pump_schedule = 1-2, 5-end
""",
    )
    cfg = load_config(p)
    assert cfg.irradiation_scenario == "pulse"
    assert cfg.ID_TRIGA == ["774"]
    assert cfg.gif is True
    assert cfg.pump_schedule == [(1.0, 2.0), (5.0, math.inf)]


def test_config_errors_are_collected(tmp_path):
    p = _write(tmp_path, "irradiation_scenario = steadyy\nflow_rate_ramp = -5\nvoxel_volume = 0\n")
    with pytest.raises(ConfigError) as e:
        load_config(p)
    msg = str(e.value)
    assert "irradiation_scenario" in msg and "flow_rate_ramp" in msg and "voxel_volume" in msg


def test_unknown_key_warns(tmp_path):
    p = _write(tmp_path, "irradiation_scenario = steady\nflow_rate_ramp = 500\nreactor_power = 250\nreactor_powr = 3\n")
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        load_config(p)
    assert any("reactor_powr" in str(x.message) for x in w)


def test_intervals():
    assert parse_intervals("32-115") == [(32.0, 115.0)]
    assert parse_intervals("150:200, 0 to 10") == [(0.0, 10.0), (150.0, 200.0)]
    with pytest.raises(ValueError):
        parse_intervals("10-5")
    with pytest.raises(ValueError):
        parse_intervals("0-10, 5-20")


def test_cases_broadcast_and_deduplicate(tmp_path):
    for i in (774, 775):
        (tmp_path / f"pulse{i}.txt").write_text("".join(f"{x} 0 0 0\n" for x in np.r_[np.zeros(1200), np.ones(100)]))
    base = "irradiation_scenario = pulse\nNmoves = 50\n"
    cfg = load_config(_write(tmp_path, base + "flow_rate_ramp = 670, 500\nID_TRIGA = 774\n"))
    assert [c.label for c in build_cases(cfg)] == ["Q670_pulse774", "Q500_pulse774"]
    cfg = load_config(_write(tmp_path, base + "flow_rate_ramp = 670\nID_TRIGA = 774, 775\n"))
    assert [c.label for c in build_cases(cfg)] == ["Q670_pulse774", "Q670_pulse775"]
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        cfg = load_config(_write(tmp_path, base + "flow_rate_ramp = 670\nID_TRIGA = 774, 774, 774\n"))
        assert len(build_cases(cfg)) == 1
    with pytest.raises(ConfigError):
        load_config(_write(tmp_path, base + "flow_rate_ramp = 670, 500, 200\nID_TRIGA = 774, 775\n"))


def test_voxel_volume_from_config_is_used(tmp_path):
    p = _write(tmp_path, "irradiation_scenario = steady\nflow_rate_ramp = 500\nreactor_power = 250\nvoxel_volume = 10\nNmoves = 10\n")
    case = build_cases(load_config(p))[0]
    assert case.dt == pytest.approx(10 / 500)


# --------------------------------------------------------------------------
# End to end
# --------------------------------------------------------------------------
def test_end_to_end_with_measurement_overlay(tmp_path):
    import matplotlib

    matplotlib.use("Agg")
    from katana.run import run

    p = _write(
        tmp_path,
        """
irradiation_scenario = steady
simulation_time = 120
flow_rate_ramp = 500
pump_schedule = 20-90
reactor_power = 250
initial_state = saturated
uncertainty_N17 = 0.08
measurement_file = meas.csv
measurement_scale = 10
gif = 1
gif_max_frames = 20
loop_view = 1
loop_view_time = 50
output_dir = out
""",
    )
    # synthetic "measurement": 0.0123 counts per Bq of the model, recorded every 0.5 s as counts/0.1 s
    cfg = load_config_without_measurement(p)
    from katana.run import run as run_once

    first = run_once(cfg, log=lambda *a: None, make_plots=False)
    r = first.results[0]
    tm = np.arange(0, 120, 0.5)
    y = (np.interp(tm, r.case.t, r.meas("N17")) * 0.0123 + 2.5) / 10  # k = 0.0123 /Bq, background 2.5 cps
    (tmp_path / "meas.csv").write_text("Time,Count_Rate\n" + "".join(f"{a},{b}\n" for a, b in zip(tm, y)))

    out = run(load_config(p), log=lambda *a: None)
    assert out.measurement.factor == pytest.approx(0.0123, rel=1e-3)
    assert out.measurement.background == pytest.approx(2.5, rel=1e-3)
    files = set(os.listdir(tmp_path / "out"))
    for f in ("summary.csv", "timeseries_Q500.csv", "KATANA_results.xlsx", "run_info.txt", "config_used.txt",
              "activity_N17.png", "measurement_comparison.png", "scenario_Q500.png", "activity_N17_Q500.gif",
              "loop_Q500.html"):
        assert f in files, f
    import pandas as pd

    ts = pd.read_csv(tmp_path / "out" / "timeseries_Q500.csv")
    assert {"A_meas_N17_lo_Bq", "A_meas_N17_hi_Bq"} <= set(ts.columns)
    assert ts.flow_cm3_s[ts.time_s < 19].max() == 0 and ts.flow_cm3_s[(ts.time_s > 21) & (ts.time_s < 89)].min() == 500


def load_config_without_measurement(path):
    raw = read_config_file(path)
    raw.pop("measurement_file")
    raw["gif"] = "0"
    raw["loop_view"] = "0"
    return build_config(raw, base_dir=os.path.dirname(path))


def test_gif_shows_what_drives_the_case():
    from katana.animation import driver_panels

    def case(flow, power):
        return SimpleNamespace(flow=np.asarray(flow, float), power_mw=np.asarray(power, float))

    assert driver_panels(case([0, 500, 0], [0.25] * 3)) == ["flow"]            # pump pulse
    assert driver_panels(case([670] * 3, [0, 30, 0])) == ["power"]             # reactor pulse
    assert driver_panels(case([0, 670, 0], [0, 30, 0])) == ["flow", "power"]   # both
    assert driver_panels(case([500] * 3, [0.25] * 3)) == ["flow"]              # constant


def test_loop_view_draws_every_voxel_in_flow_order(geom):
    """Each ring voxel is drawn once; pipe voxels are contiguous along the route."""
    from katana.loopview import build_layout

    lay = build_layout(geom)
    assert len(lay["items"]) == geom.size and all(it is not None for it in lay["items"])
    items = lay["items"]
    for a, b in zip(items, items[1:]):
        if "p" in a and "p" in b:  # consecutive pipe voxels touch
            assert np.allclose(a["p"][-1], b["p"][0], atol=1e-6)
    irr = [it["rc"] for it in items[geom.irr]]
    assert irr[0] == [0, 21] and irr[-1] == [5, 21]   # in and out at the back, column 0 on the core side
    meas = [it["rc"] for it in items[geom.meas]]
    assert meas[0] == [0, 0] and meas[-1] == [5, 0]


def test_activity_surface_needs_three_flow_rates(tmp_path):
    import matplotlib

    matplotlib.use("Agg")
    from katana.run import run

    p = _write(tmp_path, "irradiation_scenario = steady\nsimulation_time = 30\nflow_rate_ramp = 200, 400, 600\n"
                         "reactor_power = 250\nplot_3d = 1\nloop_view = 1\nloop_view_case = all\noutput_dir = out\n")
    run(load_config(p), log=lambda *a: None)
    files = os.listdir(tmp_path / "out")
    assert "activity_surface_N17.png" in files
    assert sum(f.startswith("loop_Q") for f in files) == 3


def test_cli_init_and_check(tmp_path, capsys):
    from katana.cli import main

    cfg = str(tmp_path / "config.txt")
    assert main([cfg]) == 0  # creates default config
    assert os.path.exists(cfg)
    shutil.copy(RR_FILE, tmp_path / "WACT_RR.xlsx")
    assert main([cfg, "--check"]) == 0
    assert "Configuration OK" in capsys.readouterr().out
