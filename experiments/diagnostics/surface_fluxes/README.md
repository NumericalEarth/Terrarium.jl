# Surface fluxes

Diagnostics of the sensible and latent heat fluxes in Terrarium under different aerodynamics configurations.
Run the scripts from the repository root with the environment of the diagnostics experiments, `--project=experiments/diagnostics` (see `../../README.md`).
Since Terrarium is loaded from that environment, `--project=<worktree>/experiments/diagnostics` runs them against another checkout or worktree.
Model output goes to `outputs/` and figures and tables to `plots/`.

## Single column

`run_column_surface_fluxes.jl` runs a `LandModel` without snow under an idealized diurnal cycle of atmospheric forcing, prescribed as hourly `FieldTimeSeries` inputs, once for each aerodynamics configuration: `ConstantAerodynamics`, `PrescribedAerodynamicResistance` with the neutral resistance of the scenario roughness, and `BulkRichardsonAerodynamics` without stability correction, with the default square-root unstable function, with the linear unstable function, with the square-root unstable function and the quadratic stable cutoff, and with the square-root unstable function and the inverse-linear stable function for a sweep of its factor, f_s = 1, 5, and 20 (comparison values, not calibrated).
All `BulkRichardsonAerodynamics` configurations use the default floor on the exchange coefficient, $C_h \ge 10^{-5}$.
The forcing scenario is one of:

- `summer_windy`: 9 to 21 °C, 800 W/m² peak shortwave, wind 1 to 4 m/s;
- `summer_calm`: as `summer_windy` with a constant wind of 1 m/s;
- `winter_windy`: −11 to −5 °C, 6 h of daylight with 250 W/m² peak shortwave, a clear sky, and wind 1 to 4 m/s, over a bare frozen surface;
- `winter_calm`: as `winter_windy` with a constant wind of 1 m/s, which gives strongly stable conditions;
- `rough_night`: a cold, calm, clear (polar) night, −18 to −12 °C without shortwave radiation, a clear sky, and a constant wind of 1 m/s, over a rough, forest-like surface ($z_{0m} = 1$ m, an order of magnitude from memory).

The roughness length for momentum is 0.01 m in all other scenarios, the roughness length for heat is $z_{0m} e^{-2}$, and there is no displacement height.
There is no snow component, so the winter scenarios and `rough_night` have a bare frozen surface.

The surface is bare (`none`) or has prescribed vegetation (`prescribed`):

```bash
julia --project=experiments/diagnostics experiments/diagnostics/surface_fluxes/run_column_surface_fluxes.jl winter_calm none 5
```

The script plots the diurnal cycles of the sensible and latent heat fluxes, the skin temperature, and the bulk Richardson number over the last two days, and tabulates the means and extremes of the fluxes and the skin temperature after the first day.
A second figure (`*_exchange.png`) shows the exchange coefficient $C_h$ against the bulk Richardson number, as curves of the configurations at the scenario roughness and as the values reached in the runs.
The bulk Richardson number is computed as in Terrarium, with the virtual temperatures of the air and of a saturated skin.
The `prescribed` and `neutral` configurations use the same resistance and should agree.
