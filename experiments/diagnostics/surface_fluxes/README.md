# Surface fluxes

Diagnostics of the sensible and latent heat fluxes in Terrarium under different aerodynamics configurations.
Run the scripts from the repository root with the environment of the diagnostics experiments, `--project=experiments/diagnostics` (see `../../README.md`).
Since Terrarium is loaded from that environment, `--project=<worktree>/experiments/diagnostics` runs them against another checkout or worktree.
Model output goes to `outputs/` and figures and tables to `plots/`.

## Single column

`run_column_surface_fluxes.jl` runs a `LandModel` without snow under an idealized diurnal cycle of atmospheric forcing, prescribed as hourly `FieldTimeSeries` inputs, once for each aerodynamics configuration: `ConstantAerodynamics`, `PrescribedAerodynamicResistance` with the neutral resistance of the default roughness, and `BulkRichardsonAerodynamics` without stability correction, with the default square-root unstable function, with the linear unstable function, and with the square-root unstable function and the quadratic stable cutoff.
The forcing scenario is one of:

- `summer_windy`: 9 to 21 °C, 800 W/m² peak shortwave, wind 1 to 4 m/s;
- `summer_calm`: as `summer_windy` with wind 0.1 to 0.9 m/s;
- `winter_windy`: −11 to −5 °C, 6 h of daylight with 250 W/m² peak shortwave, a clear sky, and wind 1 to 4 m/s, over a bare frozen surface;
- `winter_calm`: as `winter_windy` with wind 0.1 to 0.7 m/s, which gives strongly stable conditions.

There is no snow component, so both winter scenarios have a bare frozen surface.

The surface is bare (`none`) or has prescribed vegetation (`prescribed`):

```bash
julia --project=experiments/diagnostics experiments/diagnostics/surface_fluxes/run_column_surface_fluxes.jl winter_calm none 5
```

The script plots the diurnal cycles of the sensible and latent heat fluxes, the skin temperature, and the bulk Richardson number over the last two days, and tabulates the means and extremes of the fluxes and the skin temperature after the first day.
The `prescribed` and `neutral` configurations use the same resistance and should agree.
