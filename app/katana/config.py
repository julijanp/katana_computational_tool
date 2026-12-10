"""Configuration file parsing, defaults and validation.

The config file is plain text, one ``key = value`` per line. Lines starting
with ``#`` and text after an inline `` #`` are comments. Lists are comma
separated. Time intervals are written ``start-stop`` (seconds), e.g.
``pump_schedule = 32-115, 150-260``.

All v1 config files remain valid. Relative file paths are resolved against
the directory that holds the config file.
"""

from __future__ import annotations

import math
import os
import re
import warnings

from .nuclear import NUCLIDES

# --------------------------------------------------------------------------
# Loop geometry presets (number of 21.65 cm^3 voxels per section)
#   short : primary closed loop, used for N-16 / N-17 experiments
#   decay : long delay loop, used for O-19
# The pump volume (~5.2 l -> 240 voxels) is the same physical pump in both.
# --------------------------------------------------------------------------
LOOP_PRESETS = {
    "short": {"n_voxels_pipe1": 31, "n_voxels_pipe2": 49, "n_voxels_pump": 240},
    "decay": {"n_voxels_pipe1": 1069, "n_voxels_pipe2": 58, "n_voxels_pump": 240},
}

SCENARIOS = ("steady", "pulse", "power_file")
FLOW_UNITS = {"cm3/s": 1.0, "ml/s": 1.0, "l/s": 1000.0, "l/min": 1000.0 / 60.0, "m3/h": 1.0e6 / 3600.0}
POWER_UNITS = {"kw": 1.0e-3, "mw": 1.0, "w": 1.0e-6}  # factor to MW

# key: (type, default, section)
#   default REQUIRED means the key must be given (subject to scenario rules)
REQUIRED = object()
SCHEMA = {
    # --- GENERAL ---
    "irradiation_scenario": ("choice", REQUIRED, "general"),
    "simulation_time": ("opt_float", None, "general"),
    "Nmoves": ("int", 9000, "general"),
    "time_step": ("auto_float", "auto", "general"),
    "voxel_volume": ("float", 21.65, "general"),
    "nuclides": ("str_list", ["N16", "N17", "O19"], "general"),
    "rr_file": ("path", "WACT_RR.xlsx", "general"),
    "legacy_v1_numerics": ("bool", False, "general"),
    "initial_state": ("str", "empty", "general"),
    # --- LOOP ---
    "loop_configuration": ("str", "short", "loop"),
    "n_voxels_pipe1": ("opt_int", None, "loop"),
    "n_voxels_pipe2": ("opt_int", None, "loop"),
    "n_voxels_pump": ("opt_int", None, "loop"),
    # --- FLOW ---
    "flow_rate_ramp": ("float_list", None, "flow"),
    "pump_schedule": ("intervals", None, "flow"),
    "pump_start": ("opt_int", None, "flow"),
    "pump_stop": ("opt_int", None, "flow"),
    "flow_file": ("opt_path", None, "flow"),
    "flow_file_units": ("str", "l/s", "flow"),
    "flow_time_column": ("str", "", "flow"),
    "flow_value_column": ("str", "", "flow"),
    "flow_time_offset": ("float", 0.0, "flow"),
    # --- STEADY ---
    "reactor_power": ("opt_float", None, "steady"),
    # --- PULSE ---
    "ID_TRIGA": ("str_list", None, "pulse"),
    "freq_TRIGA": ("float", 20000.0, "pulse"),
    "MA2_TRIGA": ("int", 150, "pulse"),
    "pulse_baseline_samples": ("int", 1000, "pulse"),
    "pulse_time_offset": ("float", 0.0, "pulse"),
    "pulse_power_scale": ("float", 0.25, "pulse"),
    "pulse_file_pattern": ("str", "pulse{ID}.txt", "pulse"),
    # --- POWER FILE ---
    "power_file": ("opt_path", None, "power_file"),
    "power_file_units": ("str", "kW", "power_file"),
    "power_time_column": ("str", "", "power_file"),
    "power_value_column": ("str", "", "power_file"),
    "power_time_offset": ("float", 0.0, "power_file"),
    # --- MEASUREMENT OVERLAY ---
    "measurement_file": ("opt_path", None, "measurement"),
    "measurement_time_column": ("str", "Time", "measurement"),
    "measurement_value_column": ("str", "Count_Rate", "measurement"),
    "measurement_time_offset": ("float", 0.0, "measurement"),
    "measurement_scale": ("float", 1.0, "measurement"),
    "measurement_background": ("fit_float", "fit", "measurement"),
    "measurement_nuclide": ("str", "N17", "measurement"),
    "measurement_case": ("int", 0, "measurement"),
    "measurement_label": ("str", "Measurement", "measurement"),
    # --- UNCERTAINTY (relative, 1 sigma, applied to reaction rates) ---
    "uncertainty_N16": ("float", 0.0, "uncertainty"),
    "uncertainty_N17": ("float", 0.0, "uncertainty"),
    "uncertainty_O19": ("float", 0.0, "uncertainty"),
    # --- OUTPUT ---
    "output_dir": ("path", "output_files", "output"),
    "save_plots": ("bool", True, "output"),
    "show_plots": ("bool", False, "output"),
    "save_excel": ("bool", True, "output"),
    "save_timeseries": ("bool", True, "output"),
    "plot_zoom": ("intervals", [(0.0, 50.0)], "output"),
    # --- LOOP VIEW (animated 2D loop, HTML) ---
    "loop_view": ("bool", False, "loopview"),
    "loop_view_nuclide": ("str", "N17", "loopview"),
    "loop_view_time": ("peak_float", "peak", "loopview"),
    "loop_view_case": ("all_int", 0, "loopview"),
    "loop_view_frames": ("int", 240, "loopview"),
    "loop_view_decades": ("float", 3.0, "loopview"),
    # --- 3D PLOT (activity over time and flow rate) ---
    "plot_3d": ("bool", False, "plot3d"),
    "plot_3d_nuclide": ("str", "N17", "plot3d"),
    # --- GIF ---
    "gif": ("bool", False, "gif"),
    "gif_nuclide": ("str", "N17", "gif"),
    "gif_case": ("int", 0, "gif"),
    "gif_fps": ("int", 15, "gif"),
    "gif_stride": ("auto_int", "auto", "gif"),
    "gif_max_frames": ("int", 300, "gif"),
    "gif_log_scale": ("bool", True, "gif"),
}

ALIASES = {
    "fig": "gif",  # README v1 used 'fig'
    "nmoves": "Nmoves",
    "id_triga": "ID_TRIGA",
    "freq_triga": "freq_TRIGA",
    "ma2_triga": "MA2_TRIGA",
    "flow_rate": "flow_rate_ramp",
}


class ConfigError(ValueError):
    """Raised when the configuration cannot be used."""


class Config(dict):
    """Validated configuration. Keys are also available as attributes."""

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc


# --------------------------------------------------------------------------
# Reading
# --------------------------------------------------------------------------
_INLINE_COMMENT = re.compile(r"\s+#.*$")


def read_config_file(filename):
    """Read ``key = value`` pairs. Returns dict of raw (string) values."""
    if not os.path.exists(filename):
        raise ConfigError(f"Config file '{filename}' was not found.")
    raw = {}
    with open(filename, "r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            line = _INLINE_COMMENT.sub("", line).strip()
            if not line or line.startswith("#"):
                continue
            if "=" not in line:
                raise ConfigError(
                    f"Line {line_number} of {filename}: '{line}'. Expected 'key = value'."
                )
            key, value = (s.strip() for s in line.split("=", 1))
            if not key:
                raise ConfigError(f"Line {line_number} of {filename}: empty key.")
            if not value:
                raise ConfigError(f"Line {line_number} of {filename}: empty value for '{key}'.")
            key = _canonical_key(key)
            if key in raw:
                warnings.warn(f"'{key}' is set more than once in {filename}; line {line_number} wins.")
            raw[key] = value
    return raw


def _canonical_key(key):
    if key in SCHEMA:
        return key
    low = key.lower()
    if low in ALIASES:
        return ALIASES[low]
    for k in SCHEMA:
        if k.lower() == low:
            return k
    return key


# --------------------------------------------------------------------------
# Value coercion
# --------------------------------------------------------------------------
def _split_list(value):
    items = [v.strip() for v in str(value).split(",")]
    if any(not v for v in items):
        raise ValueError("empty item in list")
    return items


def _to_bool(value):
    v = str(value).strip().lower()
    if v in ("1", "true", "yes", "on"):
        return True
    if v in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"expected 0/1 or true/false, got '{value}'")


def _to_int(value):
    f = float(value)
    if not f.is_integer():
        raise ValueError(f"expected an integer, got '{value}'")
    return int(f)


def _num_str(x):
    """Pulse IDs etc. may be parsed as numbers; keep '774' not '774.0'."""
    try:
        f = float(x)
        if f.is_integer():
            return str(int(f))
    except ValueError:
        pass
    return str(x)


def parse_intervals(value):
    """'32-115, 150-260' -> [(32.0, 115.0), (150.0, 260.0)]. 'end' / 'inf' allowed as stop."""
    if value is None:
        return None
    if isinstance(value, list) and all(isinstance(v, tuple) for v in value):
        return value
    if str(value).strip().lower() in ("none", "off", ""):
        return []
    out = []
    for item in _split_list(value):
        m = re.fullmatch(r"\s*([0-9.eE+]+)\s*(?:-|:|to)\s*([0-9.eE+]+|end|inf)\s*", item, re.IGNORECASE)
        if not m:
            raise ValueError(f"interval '{item}' must look like 'start-stop' (seconds)")
        a = float(m.group(1))
        b = math.inf if m.group(2).lower() in ("end", "inf") else float(m.group(2))
        if b <= a:
            raise ValueError(f"interval '{item}': stop must be greater than start")
        out.append((a, b))
    out.sort()
    for (a0, b0), (a1, b1) in zip(out, out[1:]):
        if a1 < b0:
            raise ValueError(f"intervals {a0}-{b0} and {a1}-{b1} overlap")
    return out


def _coerce(key, kind, value):
    if kind == "choice" or kind == "str":
        return _num_str(value).strip()
    if kind in ("path", "opt_path"):
        return str(value).strip()
    if kind == "int":
        return _to_int(value)
    if kind == "opt_int":
        return None if str(value).lower() in ("none", "auto") else _to_int(value)
    if kind == "float":
        return float(value)
    if kind == "opt_float":
        return None if str(value).lower() in ("none", "auto") else float(value)
    if kind == "auto_float":
        return "auto" if str(value).lower() == "auto" else float(value)
    if kind == "peak_float":
        return "peak" if str(value).lower() == "peak" else float(value)
    if kind == "all_int":
        return "all" if str(value).lower() == "all" else _to_int(value)
    if kind == "fit_float":
        return "fit" if str(value).lower() == "fit" else float(value)
    if kind == "auto_int":
        return "auto" if str(value).lower() == "auto" else _to_int(value)
    if kind == "bool":
        return _to_bool(value)
    if kind == "float_list":
        return [float(v) for v in _split_list(value)]
    if kind == "str_list":
        return [_num_str(v) for v in _split_list(value)]
    if kind == "intervals":
        return parse_intervals(value)
    raise AssertionError(kind)


# --------------------------------------------------------------------------
# Building and validating
# --------------------------------------------------------------------------
def build_config(raw, base_dir="."):
    """Apply defaults, coerce types, resolve paths and validate. Returns Config."""
    errors = []
    cfg = Config()
    unknown = sorted(k for k in raw if k not in SCHEMA)
    for k in unknown:
        warnings.warn(f"Unknown config parameter '{k}' is ignored (typo?).")

    for key, (kind, default, _section) in SCHEMA.items():
        if key in raw:
            try:
                cfg[key] = _coerce(key, kind, raw[key])
            except (ValueError, TypeError) as exc:
                errors.append(f"'{key}': {exc}")
                cfg[key] = None if default is REQUIRED else default
        else:
            cfg[key] = None if default is REQUIRED else default
    cfg["_given"] = set(k for k in raw if k in SCHEMA)
    cfg["_base_dir"] = os.path.abspath(base_dir)

    if errors:
        raise ConfigError("Invalid configuration:\n  - " + "\n  - ".join(errors))
    _validate(cfg)
    return cfg


def load_config(filename):
    """Read, build and validate a config file."""
    raw = read_config_file(filename)
    cfg = build_config(raw, base_dir=os.path.dirname(os.path.abspath(filename)))
    cfg["_config_file"] = os.path.abspath(filename)
    return cfg


def resolve_path(cfg, path):
    """Resolve a path from the config relative to the config file's directory."""
    if path is None:
        return None
    path = os.path.expanduser(path)
    if os.path.isabs(path):
        return path
    return os.path.normpath(os.path.join(cfg["_base_dir"], path))


def _validate(cfg):
    errors = []
    given = cfg["_given"]

    scen = (cfg.irradiation_scenario or "").strip().lower()
    if not scen:
        errors.append("'irradiation_scenario' is required (steady, pulse or power_file).")
    elif scen not in SCENARIOS:
        errors.append(f"'irradiation_scenario' must be one of {', '.join(SCENARIOS)}; got '{cfg.irradiation_scenario}'.")
    cfg["irradiation_scenario"] = scen

    # numerics
    if cfg.simulation_time is not None and cfg.simulation_time <= 0:
        errors.append("'simulation_time' must be > 0 s.")
    if cfg.Nmoves <= 0:
        errors.append("'Nmoves' must be > 0.")
    if cfg.time_step != "auto" and cfg.time_step <= 0:
        errors.append("'time_step' must be > 0 s or 'auto'.")
    if cfg.voxel_volume <= 0:
        errors.append("'voxel_volume' must be > 0 cm^3.")
    cfg["initial_state"] = cfg.initial_state.lower()
    if cfg.initial_state not in ("empty", "saturated"):
        errors.append("'initial_state' must be 'empty' or 'saturated'.")

    # nuclides
    nucs = []
    for n in cfg.nuclides:
        key = n.upper().replace("-", "")
        if key not in NUCLIDES:
            errors.append(f"Unknown nuclide '{n}' in 'nuclides' (available: {', '.join(NUCLIDES)}).")
        elif key not in nucs:
            nucs.append(key)
    cfg["nuclides"] = nucs
    for k in ("gif_nuclide", "measurement_nuclide", "plot_3d_nuclide", "loop_view_nuclide"):
        v = cfg[k].upper().replace("-", "")
        cfg[k] = v
    if cfg.gif and cfg.gif_nuclide not in nucs:
        errors.append(f"'gif_nuclide' {cfg.gif_nuclide} is not in 'nuclides'.")
    if cfg.plot_3d and cfg.plot_3d_nuclide not in nucs:
        errors.append(f"'plot_3d_nuclide' {cfg.plot_3d_nuclide} is not in 'nuclides'.")
    if cfg.loop_view and cfg.loop_view_nuclide not in nucs:
        errors.append(f"'loop_view_nuclide' {cfg.loop_view_nuclide} is not in 'nuclides'.")
    if cfg.loop_view_time != "peak" and cfg.loop_view_time < 0:
        errors.append("'loop_view_time' must be >= 0 s or 'peak'.")
    if cfg.loop_view_frames < 2:
        errors.append("'loop_view_frames' must be >= 2.")
    if cfg.loop_view_decades <= 0:
        errors.append("'loop_view_decades' must be > 0.")
    if cfg.measurement_file and cfg.measurement_nuclide not in nucs:
        errors.append(f"'measurement_nuclide' {cfg.measurement_nuclide} is not in 'nuclides'.")
    for n in ("N16", "N17", "O19"):
        u = cfg[f"uncertainty_{n}"]
        if not 0 <= u < 1:
            errors.append(f"'uncertainty_{n}' must be a relative value in [0, 1).")

    # loop geometry
    loop = cfg.loop_configuration.lower()
    if loop not in LOOP_PRESETS and loop != "custom":
        errors.append(f"'loop_configuration' must be short, decay or custom; got '{cfg.loop_configuration}'.")
    else:
        preset = LOOP_PRESETS.get(loop, {})
        for k in ("n_voxels_pipe1", "n_voxels_pipe2", "n_voxels_pump"):
            if cfg[k] is None:
                if loop == "custom":
                    errors.append(f"'{k}' is required when loop_configuration = custom.")
                    continue
                cfg[k] = preset[k]
            if cfg[k] is not None and cfg[k] < (1 if k == "n_voxels_pipe1" else 0):
                errors.append(f"'{k}' must be >= {1 if k == 'n_voxels_pipe1' else 0}.")
        if cfg.n_voxels_pipe2 is not None and cfg.n_voxels_pump is not None and cfg.n_voxels_pipe2 + cfg.n_voxels_pump < 1:
            errors.append("The return line (n_voxels_pipe2 + n_voxels_pump) must hold at least one voxel.")
    cfg["loop_configuration"] = loop

    # flow
    if cfg.flow_file:
        if "flow_rate_ramp" in given:
            warnings.warn("'flow_file' is set: 'flow_rate_ramp' is ignored.")
        if "pump_schedule" in given or "pump_start" in given or "pump_stop" in given:
            warnings.warn("'flow_file' is set: pump_schedule / pump_start / pump_stop are ignored.")
        if cfg.flow_file_units.lower() not in FLOW_UNITS:
            errors.append(f"'flow_file_units' must be one of {', '.join(FLOW_UNITS)}.")
        cfg["flow_file_units"] = cfg.flow_file_units.lower()
    else:
        if not cfg.flow_rate_ramp:
            errors.append("'flow_rate_ramp' is required (cm^3/s) unless 'flow_file' is given.")
        elif any(q <= 0 for q in cfg.flow_rate_ramp):
            errors.append("All values in 'flow_rate_ramp' must be > 0 cm^3/s.")
        if cfg.pump_schedule is not None:
            if "pump_start" in given or "pump_stop" in given:
                warnings.warn("'pump_schedule' is set: legacy 'pump_start'/'pump_stop' (steps) are ignored.")
        else:
            ps, pe = cfg.pump_start, cfg.pump_stop
            if (ps is None) != (pe is None):
                errors.append("Give both 'pump_start' and 'pump_stop' (steps), or use 'pump_schedule' (seconds).")
            elif ps is not None:
                if ps < 0:
                    errors.append("'pump_start' must be >= 0.")
                if pe <= ps:
                    errors.append("'pump_stop' must be greater than 'pump_start'.")
        if cfg.time_step == "auto" and cfg.flow_rate_ramp and cfg.simulation_time is None and cfg.pump_schedule:
            warnings.warn(
                "'pump_schedule' is in seconds but the run length comes from 'Nmoves' (steps); "
                "consider setting 'simulation_time' so all flow rates cover the same time span."
            )

    # power
    if scen == "steady":
        if cfg.reactor_power is None:
            errors.append("'reactor_power' (kW) is required for the steady scenario.")
        elif cfg.reactor_power < 0:
            errors.append("'reactor_power' must be >= 0 kW.")
    elif scen == "pulse":
        if not cfg.ID_TRIGA:
            errors.append("'ID_TRIGA' is required for the pulse scenario.")
        if cfg.freq_TRIGA <= 0:
            errors.append("'freq_TRIGA' must be > 0 Hz.")
        if cfg.MA2_TRIGA < 1:
            errors.append("'MA2_TRIGA' must be >= 1 sample.")
        if cfg.pulse_baseline_samples < 0:
            errors.append("'pulse_baseline_samples' must be >= 0.")
        if "{ID}" not in cfg.pulse_file_pattern:
            errors.append("'pulse_file_pattern' must contain '{ID}', e.g. pulse{ID}.txt.")
    elif scen == "power_file":
        if not cfg.power_file:
            errors.append("'power_file' is required for the power_file scenario.")
        if cfg.power_file_units.lower() not in POWER_UNITS:
            errors.append("'power_file_units' must be kW, MW or W.")
    cfg["power_file_units"] = cfg.power_file_units.lower()

    # case broadcasting (flows x pulse IDs)
    n_flow = 1 if cfg.flow_file else len(cfg.flow_rate_ramp or [1])
    n_pow = len(cfg.ID_TRIGA) if (scen == "pulse" and cfg.ID_TRIGA) else 1
    if n_flow > 1 and n_pow > 1 and n_flow != n_pow:
        errors.append(
            f"'flow_rate_ramp' has {n_flow} values and 'ID_TRIGA' has {n_pow}: give one ID for all flows, "
            "or exactly one ID per flow rate."
        )

    # outputs
    if cfg.gif_fps < 1:
        errors.append("'gif_fps' must be >= 1.")
    if cfg.gif_stride != "auto" and cfg.gif_stride < 1:
        errors.append("'gif_stride' must be >= 1 or 'auto'.")
    if cfg.gif_max_frames < 2:
        errors.append("'gif_max_frames' must be >= 2.")

    # input files must exist before a long run starts
    for key in ("rr_file", "flow_file", "power_file", "measurement_file"):
        if cfg[key] and not os.path.exists(resolve_path(cfg, cfg[key])):
            errors.append(f"'{key}': file '{resolve_path(cfg, cfg[key])}' not found.")
    if scen == "pulse" and cfg.ID_TRIGA and "{ID}" in cfg.pulse_file_pattern:
        for pid in cfg.ID_TRIGA:
            p = resolve_path(cfg, cfg.pulse_file_pattern.replace("{ID}", pid))
            if not os.path.exists(p):
                errors.append(f"Pulse file for ID {pid} not found: '{p}'.")

    if errors:
        raise ConfigError("Invalid configuration:\n  - " + "\n  - ".join(errors))


# --------------------------------------------------------------------------
# Reporting
# --------------------------------------------------------------------------
def describe(cfg):
    """Human readable scenario summary (printed at start and saved to run_info)."""
    lines = [
        "=" * 60,
        "KATANA SIMULATION SCENARIO",
        "=" * 60,
        f"Scenario type        : {cfg.irradiation_scenario}",
        f"Nuclides             : {', '.join(cfg.nuclides)}",
        f"Voxel volume [cm^3]  : {cfg.voxel_volume}",
        f"Loop configuration   : {cfg.loop_configuration} "
        f"(pipe1 {cfg.n_voxels_pipe1}, pipe2 {cfg.n_voxels_pipe2}, pump {cfg.n_voxels_pump} voxels)",
        f"Time step            : {cfg.time_step}",
        "Run length           : "
        + (f"{cfg.simulation_time} s" if cfg.simulation_time is not None else f"{cfg.Nmoves} steps (Nmoves)"),
    ]
    if cfg.flow_file:
        lines.append(f"Flow                 : from file {cfg.flow_file} [{cfg.flow_file_units}]")
    else:
        lines.append(f"Flow rates [cm^3/s]  : {cfg.flow_rate_ramp}")
        if cfg.pump_schedule is not None:
            iv = ", ".join(f"{a:g}-{b:g}" for a, b in cfg.pump_schedule) or "pump off"
            lines.append(f"Pump on [s]          : {iv}")
        elif cfg.pump_start is not None:
            lines.append(f"Pump on (steps)      : {cfg.pump_start} < step < {cfg.pump_stop}  (legacy)")
        else:
            lines.append("Pump on              : whole run")
    if cfg.irradiation_scenario == "steady":
        lines.append(f"Reactor power [kW]   : {cfg.reactor_power}")
    elif cfg.irradiation_scenario == "pulse":
        lines += [
            f"Pulse IDs            : {', '.join(cfg.ID_TRIGA)}",
            f"Pulse DAQ freq [Hz]  : {cfg.freq_TRIGA:g}   moving average: {cfg.MA2_TRIGA} samples",
            f"Pulse power scale    : {cfg.pulse_power_scale:g}   time offset: {cfg.pulse_time_offset:g} s",
        ]
    else:
        lines.append(f"Power file           : {cfg.power_file} [{cfg.power_file_units}]")
    if cfg.measurement_file:
        lines.append(f"Measurement overlay  : {cfg.measurement_file}")
    lines.append(f"GIF                  : {'yes' if cfg.gif else 'no'}")
    if cfg.loop_view:
        lines.append(f"Loop view (HTML)     : {cfg.loop_view_nuclide}, opens at t = {cfg.loop_view_time}, case {cfg.loop_view_case}")
    if cfg.plot_3d:
        lines.append(f"3D activity surface  : {cfg.plot_3d_nuclide}")
    lines.append("=" * 60)
    return "\n".join(lines)


DEFAULT_CONFIG = """# ==============================
# KATANA CONFIGURATION FILE (v2.0)
# ==============================
# key = value ; '#' starts a comment ; lists are comma separated
# Relative file paths are resolved from the folder of this file.

# --- GENERAL ---
irradiation_scenario = steady      # steady | pulse | power_file
simulation_time = 300              # s (if omitted, Nmoves steps are run)
# Nmoves = 9000                    # legacy: number of steps
time_step = auto                   # s ; auto = voxel_volume / max flow rate
voxel_volume = 21.65               # cm^3
nuclides = N16, N17, O19
rr_file = WACT_RR.xlsx

# --- LOOP ---
loop_configuration = short         # short | decay | custom
# n_voxels_pipe1 = 31              # override preset values
# n_voxels_pipe2 = 49
# n_voxels_pump = 240

# --- FLOW ---
flow_rate_ramp = 670, 500, 200     # cm^3/s, one simulation per value
pump_schedule = 0-end              # s ; several intervals allowed: 32-115, 150-260
# flow_file = FLW1.csv             # measured flow rate (time, flow); overrides the two lines above
# flow_file_units = l/s            # cm3/s | l/s | l/min | m3/h

# --- STEADY MODE ---
reactor_power = 250                # kW

# --- PULSE MODE ---
ID_TRIGA = 774                     # one ID for all flows, or one per flow rate
freq_TRIGA = 20000                 # Hz, pulse recorder DAQ frequency
MA2_TRIGA = 150                    # moving average window (samples)
pulse_time_offset = 0              # s, simulation time at which the pulse record starts
pulse_power_scale = 0.25           # recorder signal -> MW (v1 calibration)

# --- POWER FILE MODE ---
# power_file = reactor_power.csv   # time [s], power
# power_file_units = kW

# --- MEASUREMENT OVERLAY (optional) ---
# measurement_file = He3_counts.csv
# measurement_time_column = Time
# measurement_value_column = Count_Rate
# measurement_time_offset = 0      # s, subtracted from the file's time column
# measurement_scale = 1            # e.g. 10 for counts per 0.1 s -> cps
# measurement_background = fit     # fit | constant background in measured units

# --- UNCERTAINTY (relative 1-sigma on reaction rates) ---
# uncertainty_N17 = 0.08

# --- OUTPUT ---
output_dir = output_files
plot_zoom = 0-50                   # s, extra zoomed plots
show_plots = 0
gif = 0                            # animated GIF (snail map, pump flow / reactor power, activity)
loop_view = 0                      # animated view of the loop (HTML): every voxel coloured by activity
# loop_view_time = peak            # s, or 'peak': time at which the view opens
plot_3d = 0                        # 3D surface: activity vs time and flow rate (3+ flow rates)
"""


def write_default_config(filename):
    with open(filename, "w", encoding="utf-8") as f:
        f.write(DEFAULT_CONFIG)
