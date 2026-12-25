# Snow accumulation and ablation

Diagnostics of the seasonal buildup and melt of snow in Terrarium, in a single column and in coupled global simulations with SpeedyWeather.
Run the scripts from the repository root with the environment of the diagnostics experiments, `--project=experiments/diagnostics` (see `../../README.md`).
Since Terrarium is loaded from that environment, `--project=<worktree>/experiments/diagnostics` runs them against another checkout or worktree, for example to compare a branch with `main`.
Model output goes to `outputs/` and figures and tables to `plots/` by default.

## Single column

`run_column_snow.jl` runs a `LandModel` with `SingleLayerSnow` for one year from 1 October under smooth daily-mean forcing, with winter accumulation, spring ablation, and a snow-free summer, for a `temperate` or `arctic` scenario, without or with prescribed vegetation:

```bash
julia --project=experiments/diagnostics experiments/diagnostics/snow/run_column_snow.jl temperate none
```

`plot_snow_column_diagnostics.jl` plots one or more runs of the same scenario (`label=file.jld2`) and tabulates the peak SWE, the melt onset and melt-out dates, the melt rate, and the water and energy balance residuals of the snowpack:

```bash
julia --project=experiments/diagnostics experiments/diagnostics/snow/plot_snow_column_diagnostics.jl new=experiments/diagnostics/snow/outputs/column_temperate_none.jld2 old=<other run>.jld2
```

## Coupled global simulations

`run_coupled_snow.jl` runs the coupled Terrarium–SpeedyWeather configuration of the JOSS paper with daily output of the snow and surface energy balance variables, by default for 2 years from 1 October 2024 at T64.
It runs on a GPU if CUDA is functional and on the CPU otherwise (`--architecture`); a lower truncation and a shorter period (`--truncation 31 --period 30d`) give a quick check on the CPU:

```bash
julia --project=experiments/diagnostics experiments/diagnostics/snow/run_coupled_snow.jl --output-dir experiments/diagnostics/snow/outputs/reference
```

`plot_snow_global_diagnostics.jl` compares one or more runs (`label=dir`) over the seasonal snow of land at 40° N and higher.
For each snow year it tabulates the buildup (peak and end-of-summer mean SWE and its change from year to year), the mean melt-out date per latitude band, and the snow that survives the summer, and it plots maps of the melt-out date and time series of the mean SWE and the snow-covered area:

```bash
julia --project=experiments/diagnostics experiments/diagnostics/snow/plot_snow_global_diagnostics.jl new=experiments/diagnostics/snow/outputs/reference old=<other run>
```

## Time step check with ERA5-Land forcing

`run_era5_snow_timestep_check.jl` runs a `LandModel` without vegetation and with `SingleLayerSnow` at 12 point sites (cold continental, maritime, and mountain snowpacks, and three snow-free sites) for 31 days from 1 January 2024, forced by hourly ERA5-Land data (`ERA5LandForcings`), with the default `IMEX` time stepper at a given step in seconds:

```bash
julia --project=experiments/diagnostics experiments/diagnostics/snow/run_era5_snow_timestep_check.jl 3600
```

`tabulate_era5_snow_timestep_check.jl` compares runs at several steps against a reference run, usually at 60 s: the minimum snow temperature, the RMS snow temperature difference, and the final SWE at the snow sites, and the RMS differences of the ground heat flux, the skin temperature, and the uppermost soil temperature at all sites, with an indicator of step-to-step oscillations of the ground heat flux:

```bash
julia --project=experiments/diagnostics experiments/diagnostics/snow/tabulate_era5_snow_timestep_check.jl experiments/diagnostics/snow/outputs/era5_snow_timestep_check_dt{60,900,1800,3600,10800}.jld2
```
