# KATANA computational tool

## Table of contents
* [General info](#general-info)
* [KATANA water activation facility](#katana-water-activation-facility)
* [Validation](#validation)
* [Setup](#setup)



## General info

Using Python to predict the activity inside the measurement snail in the KATANA water activation experiment. 
Reaction rates in irradiation volume calculated with MCNP.

The KATANA computational tool models the water activation loop using a conventional analytical approach, divided into four sections: the irradiation region (inner irradiation Snail), the observation region (outer Snail No. 1), and two transport regions (pipes and pump). The circuit is discretised into uniform volume elements of 21.65 cm $^3$, which are sequentially transported through the simulated loop. For each time step $\Delta t$, the specific activity of a given isotope in each volume element is updated according to


$A'_{t+\Delta t} = A'_t\ e^{-\lambda \Delta t} + R(1-e^{-\lambda \Delta t})$,


where $A'_t$ is the isotope-specific activity at time $t$, $\lambda$ is the decay constant, and $R$ is the average reaction rate within the region of interest. The latter is defined as  


$R = C \int \Phi(E)\,\sigma(E) N dE$.


Here, $\Phi(E)$ denotes the neutron flux, $\sigma(E)$ the microscopic cross section, and $N$ the atomic number density of the parent nuclide, calculated using the JSI TRIGA MCNP model [1]. The transport of each volume element proceeds in discrete steps determined by the volumetric flow rate.

![KATANA computational tool scheme](figures/25_10_02_katana_tool_scheme.png)

The computational tool is implemented in the Python programming language and can model a wide range of irradiation scenarios and loop geometries. Two main loop configurations are available: the short loop, optimized for radionuclides with short half-lives (N-16 and N-17), and the decay loop, which enables measurements of longer-lived activation products (O-19). In addition, the tool allows simulation of both flow transients and reactor power transients, providing flexibility for benchmarking experiments and validation studies under real experimental conditions.


Uncertainties in the KATANA computational tool are evaluated by combining contributions from nuclear data uncertainties, statistical uncertainties from Monte Carlo transport calculations, and the averaging of reaction rates across the irradiation volume. 

## KATANA water activation facility

The KATANA water activation facility was commissioned in the "Jožef Stefan" Institute TRIGA (JSI TRIGA) research reactor hall in late 2023. In 2024 and 2025, five intensive experimental campaigns were conducted at the KATANA facility as part of the EUROFusion work package Preparation of ITER Operation (WPPrIO), aimed at addressing the key challenges of water activation in future fusion reactors. More than 20 researchers from eight research groups participated in the campaigns, illustrating the collaborative nature of this ambitious project. Over 26 test days, the JSI TRIGA reactor operated for more than 200 hours and provided the necessary platform for a variety of tests and measurements.

![KATANA water activation facility scheme](figures/25_06_19_KATANA_scheme_V1_figure.png)

The KATANA water activation facility provides a controlled source of high-energy $\gamma$-rays and neutrons in the range 0.3–1.2 MeV. It was developed to enable experimental investigations of water activation phenomena and is designed for flexibility, allowing applications such as calibration of radiation detectors and dosimeters, shielding studies, validation of simulation tools for fusion cooling systems, and measurements of integral cross sections [1].

The facility comprises a closed water activation loop divided into three main components: the inner section, the outer section, and the control panel. The inner section is installed in the Radial Piercing Port (RPP) of the JSI TRIGA reactor, where neutron interactions generate short-lived radioisotopes in the water. The activated water then circulates through pipes to the outer section, located inside the concrete shielding adjacent to the RPP. This outer section consists of two circuits connected by a three-way valve: a short primary loop and a longer delay loop. For the experiments described in this work, only the primary loop was used, as the radionuclide of interest has a short half-life. The activated water is continuously monitored in the measurement volume before being recirculated into the inner section. The system is operated and controlled remotely from the control panel positioned behind the concrete shielding [1,2,3].

## Validation

### Pump transient scenario

The experiments with neutrons from the decay of $^{17}$ N were conducted on October 3, 2025 with reactor core configuration no. 262, and the reactor operating at full power in steady state. During the experiments, a single $^{3}$ He detector with a CAEN data acquisition system was used, positioned inside the outer measurement volume, as shown in Figure below. The KATANA water activation facility was operated in the primary closed water loop configuration (short loop).

![KATANA computational tool validation](figures/25_10_25_KATANA_validation_FLW1.png)

The count rate of the $^3$ He detector is calculated from the measured signal spectra by considering the entire spectrum associated with the $^{3}$ He (n,p) $^{3}$ H reaction and dividing by the measurement time. The KATANA computational tool was used to calculate the $^{17}$ N activity within Snail No. 1. 

The measurements from the experiment and its simulation are shown in Figure above. The upper graph displays the measured count rate from the $^3$ He detector (blue points with error bars) and the corresponding activity predicted by the KATANA computational tool (red line) with its uncertainty band (pink shaded area). The lower graph shows the measured (blue) and computed (red) flow rate evolution during the pump transient. The KATANA operation scenario involved a step increase in flow rate from 0 l/s - 0.5 l/s, followed by a return to 0 l/s after approximately 100 s. The good agreement between measured and simulated responses confirms the capability of the KATANA computational tool to model accurately the dynamic behaviour of activation and decay during transient flow conditions.

The comparison between the measured KATANA neutron response and the computational model shows excellent agreement within the combined experimental and computational uncertainties. The initial transient peak is reproduced with high fidelity, confirming that the model accurately captures the buildup and decay kinetics of $^{17}$ N. After the pump stops, the calculated and measured signals both follow the exponential decay of activated $^{17}$ N atoms precisely. The close correspondence between the measured and modelled decay profiles further confirms that the measured signal originates from $^{17}$ N decay, as its time evolution is fully consistent with the calculated activity of transported $^{17}$ N atoms. 

These results demonstrate that the flow field in the activation loop can be effectively represented by assuming a uniform flow profile in the computational model, as potential non-uniformities in velocity distribution or mixing have a negligible impact on the predicted activity transport and decay behaviour.

### Reactor transient scenario

## Setup

Version 0.2 (December 2026). See [CHANGELOG.md](CHANGELOG.md) for what changed since v0.1.

Requirements: Python ≥ 3.8 with NumPy, Pandas, Matplotlib, openpyxl and Pillow.

```
$ cd app
$ pip install -r requirements.txt
$ python3 KATANA_computational_tool.py                  # runs config.txt
$ python3 KATANA_computational_tool.py my_case.txt      # any config file
$ python3 KATANA_computational_tool.py --help
```

Command-line options:

| Option | Meaning |
|---|---|
| `config` | configuration file (default `config.txt`; a documented default is created if it is missing) |
| `-o DIR`, `--output-dir DIR` | override `output_dir` |
| `--check` | validate the config and all input files, then exit |
| `--no-plots` | write tables only |
| `--show` | open the plot windows at the end |
| `--init` | write a documented default config file |
| `-q` | quiet |

### Code layout

```
app/
  KATANA_computational_tool.py   entry point
  katana/
    config.py      config parsing, defaults, validation
    geometry.py    loop as a ring of voxels (snails, pipes, pump)
    nuclear.py     half-lives, reaction-rate table
    scenarios.py   reactor power and flow on the simulation time grid
    engine.py      transport + activation (vectorised)
    outputs.py     CSV / Excel / run record, measurement fit
    plotting.py    PNG figures
    animation.py   GIF
    loopview.py    animated loop picture (HTML)
    plot3d.py      3D activity surface
  examples/        ready-to-run configs (pump pulse GIF, pump cycles, flow file, power file,
                   flow ramp with 3D surface, reactor pulse GIF + loop view, pulse 774 validation)
  tests/           regression and analytic tests (python -m pytest tests -q)
```

The loop is unrolled into one array in flow order (irradiation snail, pipe 1, measurement snail, pipe 2 + pump). Each time step the water is shifted by the number of voxels pumped, then every voxel is updated with
$A'_{t+\Delta t} = A'_t e^{-\lambda \Delta t} + P(t)\,R\,(1-e^{-\lambda \Delta t})$, where $P$ is the reactor power in MW and $R$ the reaction rate per MW (non-zero only in the irradiation snail). With a constant flow and `time_step = auto` this is exactly the v1 scheme (one voxel per step); the tests check voxel-by-voxel agreement with the v1 functions and with the closed-form recirculating equilibrium. The simulation itself is about 50× faster than v1 (0.4 s instead of ≈ 19 s for the three-flow-rate sample config).

### KATANA Configuration Guide (`config.txt`)

The simulation is controlled by a plain text file, one `parameter_name = value` per line.

- Lines starting with `#` and anything after ` #` are comments; empty lines are ignored
- Lists are comma separated: `flow_rate_ramp = 670, 500, 200`
- Time intervals are `start-stop` in seconds; `end` means the end of the run: `pump_schedule = 32-115, 150-end`
- Relative file paths are resolved from the folder of the config file
- Unknown parameter names produce a warning (typos are not silently ignored); all errors are reported together before the run starts

v1 config files run unchanged.

#### Example: pump transient at full power (the 3 October 2025 validation scenario)

```
irradiation_scenario = steady
simulation_time = 200          # s
initial_state = saturated      # reactor at power long before the pump starts
flow_rate_ramp = 500           # cm^3/s
pump_schedule = 32-115         # s
reactor_power = 250            # kW
uncertainty_N17 = 0.08
```

This reproduces the published curve: peak ≈ 4800 Bq of N-17 at 39 s, plateau ≈ 3000 Bq, decay after the pump stops (`app/examples/config_flow_transient.txt`).

#### Example: TRIGA pulse with the pump running

```
irradiation_scenario = pulse
simulation_time = 60
flow_rate_ramp = 670
ID_TRIGA = 774
pulse_time_offset = 5          # s, the pulse record starts 5 s into the run
gif = 1
```

#### Parameters

##### General

| Parameter | Type | Default | Description |
|---|---|---|---|
| `irradiation_scenario` | string | required | `steady`, `pulse` or `power_file` |
| `simulation_time` | float | – | run length in s (same time span for every flow rate) |
| `Nmoves` | int | 9000 | number of steps, used when `simulation_time` is not given (v1 behaviour) |
| `time_step` | float or `auto` | `auto` | step in s; `auto` = `voxel_volume` / flow rate (one voxel per step) |
| `voxel_volume` | float | 21.65 | voxel volume in cm³ |
| `nuclides` | list | `N16, N17, O19` | nuclides to simulate |
| `rr_file` | path | `WACT_RR.xlsx` | reaction-rate table (columns `N16RR`, `N17RR`, `O19RR`, 22 rows, per cm³·s at 1 MW) |
| `initial_state` | string | `empty` | `empty` (fresh water) or `saturated` (irradiation snail at saturation for the initial power) |
| `legacy_v1_numerics` | 0/1 | 0 | reproduce v1 to machine precision (see CHANGELOG) |

##### Loop geometry

| Parameter | Type | Default | Description |
|---|---|---|---|
| `loop_configuration` | string | `short` | `short` (primary loop), `decay` (delay loop) or `custom` |
| `n_voxels_pipe1` | int | 31 / 1069 | irradiation snail → measurement snail |
| `n_voxels_pipe2` | int | 49 / 58 | measurement snail → pump → irradiation snail |
| `n_voxels_pump` | int | 240 | pump volume (≈ 5.2 l) |

##### Flow

| Parameter | Type | Default | Description |
|---|---|---|---|
| `flow_rate_ramp` | float or list | required* | flow rate(s) in cm³/s; one simulation per value |
| `pump_schedule` | intervals | whole run | pump-on intervals in s, any number of start/stop cycles |
| `pump_start`, `pump_stop` | int | – | legacy v1 pump window in steps (used only without `pump_schedule`) |
| `flow_file` | path | – | measured flow rate (e.g. FLW1 log); replaces `flow_rate_ramp` and `pump_schedule` |
| `flow_file_units` | string | `l/s` | `cm3/s`, `l/s`, `l/min` or `m3/h` |
| `flow_time_column`, `flow_value_column` | string | first two numeric columns | column names in the flow file |
| `flow_time_offset` | float | 0 | s, added to the file's time |

\* not needed when `flow_file` is given. Flow files may be CSV, semicolon/tab/space separated text or xlsx, with or without a header. With a varying flow the water moves a whole number of voxels per step and the remainder is carried over, so the pumped volume is conserved exactly.

##### Steady-state mode

| Parameter | Type | Description |
|---|---|---|
| `reactor_power` | float | reactor power in kW |

##### Pulse mode

| Parameter | Type | Default | Description |
|---|---|---|---|
| `ID_TRIGA` | int or list | required | pulse ID(s): one for all flow rates, one per flow rate, or several pulses at one flow rate |
| `freq_TRIGA` | float | 20000 | pulse recorder DAQ frequency in Hz |
| `MA2_TRIGA` | int | 150 | moving-average window in samples |
| `pulse_baseline_samples` | int | 1000 | samples averaged for the zero offset |
| `pulse_time_offset` | float | 0 | s, simulation time at which the pulse record starts |
| `pulse_power_scale` | float | 0.25 | recorder signal → MW (the v1 calibration) |
| `pulse_file_pattern` | string | `pulse{ID}.txt` | pulse file name |

The recorder signal is integrated exactly over every time step, so the pulse energy is conserved for any flow rate.

##### Power-file mode (real reactor power history)

| Parameter | Type | Default | Description |
|---|---|---|---|
| `power_file` | path | required | time [s], power |
| `power_file_units` | string | `kW` | `kW`, `MW` or `W` |
| `power_time_column`, `power_value_column` | string | first two numeric columns | column names |
| `power_time_offset` | float | 0 | s |

##### Measurement overlay (optional)

| Parameter | Type | Default | Description |
|---|---|---|---|
| `measurement_file` | path | – | detector data, e.g. ³He count rate |
| `measurement_time_column`, `measurement_value_column` | string | `Time`, `Count_Rate` | column names |
| `measurement_time_offset` | float | 0 | s, subtracted from the file's time |
| `measurement_scale` | float | 1 | e.g. 10 for counts per 0.1 s → cps |
| `measurement_background` | `fit` or float | `fit` | background in measured units |
| `measurement_nuclide`, `measurement_case` | | `N17`, 0 | which activity curve and which case to compare with |

The tool fits `measurement = k · A + b` and plots the measurement as `(y − b)/k` on the activity axis, so model and data share one scale. `k` (e.g. cps per Bq) is written to `summary.csv` and `run_info.txt`.

##### Uncertainty

`uncertainty_N16`, `uncertainty_N17`, `uncertainty_O19`: relative 1σ uncertainty of the reaction rate. The activity is linear in the reaction rate, so it is shown as a ±band in the plots and as `lo`/`hi` columns in the time series.

##### Output

| Parameter | Type | Default | Description |
|---|---|---|---|
| `output_dir` | path | `output_files` | output folder |
| `save_plots`, `save_excel`, `save_timeseries` | 0/1 | 1 | |
| `show_plots` | 0/1 | 0 | open plot windows at the end |
| `plot_zoom` | intervals | `0-50` | extra zoomed activity plots; `none` to skip |
| `gif` | 0/1 | 0 | animated GIF (`fig` is accepted as an alias) |
| `gif_nuclide`, `gif_case` | | `N17`, 0 | what to animate |
| `gif_fps`, `gif_max_frames`, `gif_stride` | | 15, 300, `auto` | frame rate and number of frames |
| `gif_log_scale` | 0/1 | 1 | log colour scale for the snail map |
| `loop_view` | 0/1 | 0 | animated view of the loop, every voxel coloured by activity (see below) |
| `loop_view_nuclide` | string | `N17` | nuclide shown first |
| `loop_view_time` | float or `peak` | `peak` | time at which the view opens; `peak` = peak of the measurement-snail activity |
| `loop_view_case` | int or `all` | 0 | case(s) to draw |
| `loop_view_frames` | int | 240 | time frames stored |
| `loop_view_decades` | float | 3 | range of the log colour scale |
| `plot_3d` | 0/1 | 0 | 3D surface of the measurement-snail activity over time and flow rate (3+ flow rates) |
| `plot_3d_nuclide` | string | `N17` | nuclide for the surface |

The GIF adapts to the scenario: it animates the pump flow for a pump pulse, the reactor power for a reactor pulse, or both, under the measurement-snail activity map and above the activity curves of all cases (the measurement too, if given).

`loop_view = 1` writes `loop_<case>.html`, an animated picture of the loop as in the experiment: TRIGA core, radial piercing port, irradiation snail, pipe 1, measurement snail with the detector position, pump and return line. Every model voxel is one cell, drawn in flow order and coloured by its activity, so you can watch activated water leave the irradiation snail and pass the detector. The snails are drawn as the model sees them, 6 passes × 22 voxels with column 0 on the core side and 180° turns at alternating ends; the layout is schematic, not to scale. A time slider, play button, nuclide switch and linear/log colour scale are built in; hovering a cell shows its activity; *Save PNG* exports the picture. The file is self-contained and works offline.

`plot_3d = 1` writes `activity_surface_<nuclide>.png`, the measurement-snail activity as a 3D surface over time and flow rate (three or more flow rates).

#### Output files

| File | Content |
|---|---|
| `summary.csv` | per case: time step, transit times, peak and final activity per nuclide, fitted measurement factor |
| `timeseries_<case>.csv` | time, flow, voxels moved, power, measurement- and irradiation-snail activity per nuclide |
| `KATANA_results.xlsx` | summary, one sheet per nuclide (time/activity per case), scenario per case |
| `activity_<nuclide>.png`, `..._zoom_*.png` | activity in the measurement snail |
| `activity_vs_flow.png` | activity vs flow rate (several flow rates) |
| `scenario_<case>.png` | power and flow used in the run |
| `pulse_<ID>_<case>.png` | pulse record, moving average and per-step power |
| `measurement_comparison.png` | model vs measurement |
| `activity_<nuclide>_<case>.gif` | snail activity map, pump flow and/or reactor power, activity curves |
| `loop_<case>.html` | animated loop picture, every voxel coloured by activity over time |
| `activity_surface_<nuclide>.png` | 3D activity over time and flow rate |
| `run_info.txt` | version, date, software versions, resolved scenario, SHA-256 of every input file, loop volumes and transit times, warnings |
| `config_used.txt` | copy of the config |

#### Required input files

- `WACT_RR.xlsx` → reaction rates (MCNP, JSI TRIGA model)
- `pulse<ID>.txt` → TRIGA pulse recorder data (pulse mode)
- optional flow, power and measurement files as configured

## References

[1] [D. Kotnik, J. Peric, D. Govekar, L. Snoj, and I. Lengar. “KATANA - water activation facility at JSI
TRIGA, Part I: Final design and activity calculations.” Nuclear Engineering and Technology (2024).](https://doi.org/10.1016/j.net.2024.09.036)

[2] [D. Kotnik, J. Peric, D. Govekar, L. Snoj, and I. Lengar. “KATANA - water activation facility at JSI
TRIGA, Part II: First experiments." Nuclear Engineering and Technology (2024).](https://doi.org/10.1016/j.net.2024.10.052)

[3] [J. Peric, D. Kotnik, L. Snoj, and V. Radulovič. “Neutron emission from water activation: Experiments and modeling under fusion-relevant conditions at the KATANA facility.” Fusion Engineering and Design, volume 216, p. 115052 (2025).](https://doi.org/10.1016/j.fusengdes.2025.115052)

[4] [J. Peric, D. Kotnik, D. Govekar, L. Snoj, and V. Radulovič. “Validating a simplified water-activation transport model using time-resolved reactor-pulse neutron measurements at KATANA.” Nuclear Engineering and Technology (2025).](https://doi.org/10.1016/j.net.2025.104090)
  


  
