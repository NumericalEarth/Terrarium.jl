# Fix the precipitation heat flux into the snowpack

> Status: **completed**. Fix and regression tests implemented; full test suite passes.

Date of initial draft: 2026-12-02

Author: Claude Opus 5.5, Claude Code

Reviewer: Brian Groenke (brian.groenke@pik-potsdam.de)

Base revision: ba40c8a7d

## Originating prompt

> Create a new worktree and draft a short plan to fix the T_ref units bug in the rain on snow energy flux

## Problem description

`compute_snow_precip_heat_flux` in `src/processes/snow/energy/snow_energy.jl` compares the air temperature `T_air` (°C) against `temperature_reference` (273.16 K):

```julia
T_ref = constants.thermodynamics.temperature_reference
Q_snow = ρ_w * P_s * (cp_i * min(T_air, T_ref) - L_sl)
Q_rain = ρ_w * R_on_snow * cp_w * max(T_air, T_ref)
```

`max(T_air, T_ref)` is therefore always 273.16, so all rain on snow carries the sensible heat of water at about 273 °C into the pack.
For 2 mm/day of rain this is about 26 W/m², enough to melt about 6.7 mm/day of ice.
`min(T_air, T_ref)` is just `T_air`, so fresh snow falling at air temperatures above 0 °C (mixed precipitation) carries positive sensible heat.

The bug was introduced in 59d6eb4d3 ("Use T_ref in compute_snow_precip_heat_flux"), which replaced `zero(NF)` with `T_ref`.

## Background

The snow validation for #330 (single-column seasonal cycle) found that the snowpack energy rose by about 110 MJ/m² over the melt season while the surface and basal heat fluxes supplied only about 12 MJ/m², on both the tiled branch and main.
A per-step probe of a temperate column on a melt-season day showed the stored snow energy tendency (26.13 W/m²) to equal the sum of its terms only when the rain term is evaluated at 273.16 °C (25.68 W/m² of the 26.13 W/m²).
The pack consequently melted at about 9 mm/day with essentially no surface energy input, which advanced melt-out in the columns and in the coupled global runs.

The enthalpy reference of the `FreeWater` closure is liquid water at 0 °C, so the advected heat must be measured relative to 0 °C in the units of `T_air` (°C).

## Summary of changes

1. In `compute_snow_precip_heat_flux`, replace `temperature_reference` by the freezing point in °C, `T_f = kelvin_to_celsius(c, c.temperature_water_freeze)` (0 °C by construction of the °C scale):
   fresh snow carries `cp_i·min(T_air, T_f) − L_sl` and rain carries `cp_w·max(T_air, T_f)`, per unit mass.
2. State in the docstring that `T_air` is in °C and that the heat is relative to liquid water at the freezing point.
3. Fix the docstrings of `ThermodynamicConstants`: `temperature_reference` is the Thermodynamics.jl reference temperature `T_0` (the triple point, 273.16 K), not 0 °C, and the specific heat capacities are in J/(kg·K), not J/(m³·K).

## Testing and verification

Add to `test/snow/snow_model_tests.jl`, next to the existing snowfall tests:

- rain on snow at `T_air = 3 °C` gives `tendencies.snow_energy ≈ ρ_w·f·R·cp_w·3`;
- snowfall at `T_air = 0.5 °C` gives `tendencies.snow_energy ≈ −ρ_w·P_s·L_sl` (no positive sensible heat).

Run the snow and coupled land model tests with `julia +release`, then the full suite.
The draft doc build cannot run in the sandbox (SSH host-key prompt), so the user will run it.

After merging, merge main into `bg/snow-surface-tiling` and rerun the column and global snow validation of #330.

## Documentation changes

Docstrings of `compute_snow_precip_heat_flux` and `ThermodynamicConstants`.

## Known limitations

Rain still arrives at the air temperature, not the wet-bulb temperature, and snowfall at the air temperature clipped at 0 °C.
Both are unchanged from the intended behavior before 59d6eb4d3.

## Future work

None.

## Revision log

1. 2026-12-02 (Claude Opus 5.5): use the freezing point `temperature_water_freeze` instead of `temperature_reference`, and fix the `ThermodynamicConstants` docstrings.

> fIx the docstring in thermodynamic constants and change to the freezing point

2. 2026-12-02 (Claude Opus 5.5): add a `Base.show` method for `ThermodynamicConstants` that restores the default positional output, since Thermodynamics.jl v1.4 defines a keyword-style `show` for all `AbstractThermodynamicsParameters`, which broke the `constants.jl` doctests in the documentation build.

> Add the show dispatch in the fix-rain-on-snow-heat worktree
