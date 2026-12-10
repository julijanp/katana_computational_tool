# Changelog

## 2.0.0 — December 2026

### Open issues addressed
| Issue | What 2.0 does |
|---|---|
| #1 Steady state irradiation scenario | `steady` scenario with power from the config; real reactor power history via `irradiation_scenario = power_file`; `initial_state = saturated` |
| #3 Add flow rate scenarios | any number of pump start/stop cycles (`pump_schedule`, s); measured flow rate (`flow_file`); common time axis (`simulation_time`) |
| #4 Pulse irradiation scenario validation | pulse parameters from the config, energy-conserving pulse resampling, multi-flow pulse bug fixed, measurement overlay with fitted k and background; `examples/config_pulse774_validation.txt` reproduces the v1 comparison once the 3He data file is added |
| #5 3D plot - result output | `loop_view = 1`: animated picture of the loop as in the experiment (core, RPP, irradiation snail, pipes, measurement snail with detector, pump), every voxel coloured by activity, with time playback; `plot_3d = 1`: activity over time and flow rate as a 3D surface |
| #6 KATANA pump pulse - GIF generation | GIF works for any case; animates pump flow (pump pulse), reactor power (reactor pulse) or both; all cases and the measurement on the activity panel; frame count limited |

### New
- **Several pump start/stop cycles**: `pump_schedule = 20-80, 120-180, 240-end` (seconds).
- **Measured flow rate**: `flow_file` (FLW1 log or any time/flow table; cm3/s, l/s, l/min, m3/h). The pumped volume is conserved exactly when the flow varies.
- **Real reactor power history**: `irradiation_scenario = power_file` (time/power table in kW, MW or W).
- **Common time axis**: `simulation_time` (s) gives every flow rate the same time span; `Nmoves` still works.
- **Loop presets**: `loop_configuration = short | decay | custom`, with section sizes overridable.
- **Initial state**: `initial_state = saturated` starts with the irradiation snail at saturation (reactor at power before the pump starts), as in the validation experiments.
- **Measurement overlay**: `measurement_file` plots detector data against the model; the scale factor k (e.g. cps per Bq) and background are fitted and reported.
- **Uncertainty band**: `uncertainty_N16/N17/O19` (relative 1σ on the reaction rate).
- **Pulse parameters from the config**: `freq_TRIGA`, `MA2_TRIGA`, `pulse_time_offset`, `pulse_power_scale`, `pulse_baseline_samples`, `pulse_file_pattern`. Several pulses can be compared at one flow rate.
- **Outputs**: `summary.csv`, per-case `timeseries_*.csv`, `KATANA_results.xlsx`, scenario and pulse-processing plots, `run_info.txt` with software versions and SHA-256 of every input file, `config_used.txt`. Everything goes to `output_dir`.
- **GIF** that works for any case: snail activity map, pump-flow and/or reactor-power trace, activity curves of all cases (with measurement if given); frame count limited by `gif_max_frames`.
- **Loop view** (`loop_<case>.html`, self-contained, offline): `loop_view`, `loop_view_nuclide`, `loop_view_time`, `loop_view_case`, `loop_view_frames`, `loop_view_decades`.
- **3D surface**: `plot_3d`, `plot_3d_nuclide`.
- **Command line**: `python KATANA_computational_tool.py [config] [--check] [--no-plots] [--show] [-o DIR] [--init]`.
- **Config checking**: all errors reported at once before the run; unknown keys warned; inline comments; input files checked for existence up front.
- **Tests** (`app/tests`): voxel-by-voxel regression against the v1 functions, closed-form recirculating equilibrium, exponential decay, ring closure, volume and energy conservation, config parsing, end-to-end run.
- **Speed**: vectorised engine, about 50× faster simulation.

### Fixed (v1 behaviour)
1. Pulse mode with several flow rates: the irradiation scenario was rebuilt inside the flow loop and only the last one kept, so every flow rate was simulated with the power history resampled for the last flow rate's time step.
2. `voxel_volume` from the config was ignored (21.65 cm3 was hard-coded).
3. A single `ID_TRIGA` value (as in the README example) crashed; plot file names used `ID_TRIGA[1]`, which crashed with fewer than two IDs.
4. `irradiation_scenario = Steady` (capitalised) passed validation, then no scenario was built and the run stopped with a NameError.
5. `gif = 1` failed with more than one flow rate (time array of all flows passed as one), needed a hard-coded He-3 CSV that is not in the repository, had a hard-coded title (pulse 774, 0.66 l/s) and rendered one frame per step (9000 frames).
6. Figure numbers were reused: in pulse mode the pulse plot and the saturation-activity plot were drawn on the same figure, and the resampling plot accumulated across flow rates.
7. Pulse resampling used bins of width T/(int(T/Δt)−1) instead of Δt, which under-counted the pulse energy (0.29 % at 670 cm3/s, more at higher flow) and stretched the time axis slightly; the first bin was set to 0.
8. At the steps `pump_start` and `pump_stop` neither transport nor decay was applied, so the measurement snail and pipes froze for one step (relevant once several pump cycles are possible).
9. The time axis `linspace(0, N·Δt, N)` had a step of N/(N−1)·Δt.
10. README parameters `freq_TRIGA` and `MA2_TRIGA` were ignored; the README called the GIF switch `fig` while the code read `gif` (both accepted now).
11. Results were not written to file (the Excel section was empty); pulse plots went to the working directory instead of the output folder; `plt.show()` blocked batch runs.
12. `pump_start`/`pump_stop` were in steps, so the same config meant different times at different flow rates (still supported; `pump_schedule` is in seconds).

### Numerical differences to v1
- The voxel that enters the irradiation snail decayed twice in its entry step in v1. v2 applies exactly one decay per step to every voxel. Effect on the steady-state measurement-snail activity for the sample flow rates (670, 500, 200 cm3/s): v2 is higher by at most 0.06 % (N-16), 0.03 % (N-17) and 0.13 % (O-19). `legacy_v1_numerics = 1` restores the v1 arithmetic; with it v2 matches v1 to machine precision (checked in the tests).
- Pulse runs: the peak activity is 0.29 % higher than v1 at 670 cm3/s because the full pulse energy is now deposited (item 7).
- Time stamps refer to the end of each step, t = (f+1)·Δt; v1 labelled the same state ≈ f·Δt. Curves therefore appear one step (≈ 0.03 s) later than in v1.
- Steady state at 250 kW and 0.5 l/s: N-17 plateau 2992 Bq in both versions, matching the published validation.

### Notes
- The pump volume is 240 voxels (≈ 5.2 l) in both loop presets, as in the v1 short-loop setting; the commented v1 decay-loop line used 185 voxels.
- `pulse_power_scale = 0.25` keeps the v1 conversion of the pulse recorder signal. Together with reaction rates normalised to 1 MW, steady-state power enters as kW/1000; check the scale if the recorder calibration changes.
