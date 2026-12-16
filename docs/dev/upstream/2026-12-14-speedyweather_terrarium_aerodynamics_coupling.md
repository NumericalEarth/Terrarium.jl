# SpeedyWeatherTerrariumExt: coupling changes for the Terrarium aerodynamics schemes

> Status: **planned**. Changes to `SpeedyWeatherTerrariumExt` in SpeedyWeather.jl that go with the aerodynamics schemes of Terrarium; to be made on a SpeedyWeather development branch and proposed upstream separately. Nothing has been changed in SpeedyWeather.jl.

Date of initial draft: 2026-12-14

Author: Claude Sonnet 5.5 (claude-sonnet-5-5), Claude Code

Related plan: `docs/dev/plans/2026-12-14-1-paladyn_aerodynamics.md` (section 6)

Reference revision of SpeedyWeather.jl: `0728c1d07` (`upstream/main`); line numbers below refer to the `SpeedyWeather/` package directory at that revision and are taken from the plan.

## Background

The coupling extension `ext/SpeedyWeatherTerrariumExt/coupling.jl` sets Terrarium's atmospheric inputs every atmospheric step (`coupling.jl:493-519`).
The `air_temperature` input is currently the temperature of the lowest full model level in degrees Celsius, not lowered to the surface (`:496-497`, `:508`, `:512`).
SpeedyWeather's `SurfaceCondition` already computes the temperature lowered to the surface along a dry adiabat, `T σ^(-κ)`, and stores it in Kelvin as `vars.parameterizations.surface_air_temperature` (`src/parameterizations/surface_fluxes/surface_condition.jl:56-70`) before `land_timestep!` runs (`src/time_stepping/time_integration.jl:120`, `:123`).

## Change 1: surface-lowered air temperature

`timestep!` copies `vars.parameterizations.surface_air_temperature` (K) into Terrarium's `air_temperature` input instead of the lowest-level `vars.grid.temperature` (`coupling.jl:496-497`, `:508`), followed by the existing conversion to degrees Celsius (`:512`).

- No new SpeedyWeather method is needed.
- Terrarium's `T_a - T_s` then approximates the potential temperature difference referenced to the surface, as the bulk Richardson number of `BulkRichardsonAerodynamics` requires, with dry temperatures.
- The change affects Terrarium's sensible heat flux and bulk Richardson number for every aerodynamics type, including `ConstantAerodynamics`, so all coupled comparison runs must use the changed extension.
- The extension reads the lowest-level temperature at the step selected by `which_prognostic_step(..., DummyParameterization())` (`coupling.jl:496`), while `SurfaceCondition` uses `get_prognostic_step(..., surface_condition)` (`surface_condition.jl:57`). That both select the same leapfrog step has not been checked and must be verified with the change.
- The `timestep!` method for `PrimitiveDryModel` sets `air_temperature` from the lowest level in the same way (`coupling.jl:582-599`) and gets the same change.

This change does not depend on the Terrarium changes.

## Change 2: aerodynamic resistance from SpeedyWeather's drag

When the Terrarium model's atmosphere has `PrescribedAerodynamicResistance`, `timestep!` computes `rₐ = 1 / (C_h,land V_s)` from `vars.parameterizations.land.boundary_layer_drag_heat` and `surface_wind_speed`, and copies it into Terrarium's `aerodynamic_resistance` input with `copy_unmasked!`, next to the other forcings (`coupling.jl:508-519`).
The floor `drag_min` of `BulkRichardsonDrag` (`drag.jl:61-62`) and the gusts in `surface_wind_speed` keep `rₐ` finite.

This change requires a Terrarium release that contains `PrescribedAerodynamicResistance`, within SpeedyWeather's compat bound for Terrarium (`Terrarium = "0.2"`, `Project.toml:44`, `:61`, `:102`) or with the bound raised.

## Verification

- With `PrescribedLandHeatFlux` and `PrescribedLandHumidityFlux` configured, so that Terrarium's fluxes reach the atmosphere, the coupled comparison runs listed in the plan ("Coupled comparison runs") use both changes.
- The `air_temperature` input of Terrarium equals `surface_air_temperature` converted to degrees Celsius.
- The `aerodynamic_resistance` input equals `1 / (boundary_layer_drag_heat * surface_wind_speed)` at every land point.

## Notes on naming

SpeedyWeather exports its own `ConstantSurfaceRoughness` and has an unexported `AbstractSurfaceRoughness`. Terrarium does not export `ConstantSurfaceRoughness`, so `using SpeedyWeather, Terrarium` gives no ambiguity; Terrarium's type is `Terrarium.ConstantSurfaceRoughness`.
